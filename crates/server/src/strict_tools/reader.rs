//! Reads the calls of a reply that was held to them ([`super::grammar`], or `tool_choice::grammar` with a strict function).
use super::heads::{Heads, Scan};
use super::value::arguments;
use super::Calls;
use crate::tool_choice::Layout;
use crate::tools::{outside_cdata, partial_marker, ToolCall, ToolSchemas, ToolSyntax};
use std::sync::Arc;

/// Splits the text of a reply with strict tools into its text and its calls: the inverse of the grammar it was written under. The calls of a
/// function that is not marked are read by the family's own parser. (Mistral's calls are read from their tokens, `formats::mistral`.)
pub struct Reader {
    calls: Arc<Calls>,
    heads: Heads,
    syntax: ToolSyntax,
    schemas: ToolSchemas,
    /// The text that is not given out yet.
    buf: String,
    at: At,
    closed: bool,
    /// The most calls the reply may carry; `None` is no cap.
    max_calls: Option<usize>,
    n_calls: usize,
}

/// Where the reader stands.
#[derive(Clone, Copy)]
enum At {
    Text,
    /// A call without its outer marker has just ended: the closing one may still follow it.
    AfterBare,
    /// In DeepSeek's block, before a call or its end.
    Block,
    /// In a call: `open` was taken off the text, `close` ends it. No closing marker before byte `from` does.
    Call {
        open: &'static str,
        close: &'static str,
        from: usize,
    },
}

const CALL_END: &str = "</tool_call>";
const FUNCTION_END: &str = "</function>";
const BLOCK: &str = " calls>";
const BLOCK_END: &str = "</｜DSML｜ calls>";
const INVOKE: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_END: &str = "</｜DSML｜ invoke>";

/// What the text up to a closing marker is.
enum Found {
    Call(ToolCall),
    /// A call that goes on after that marker.
    Part,
    Text,
}

impl Reader {
    pub fn new(calls: Arc<Calls>, syntax: ToolSyntax, schemas: ToolSchemas) -> Self {
        let heads = Heads::new(calls.layout, calls.tools.iter().map(|t| t.name.as_str()));
        Self { calls, heads, syntax, schemas, buf: String::new(), at: At::Text, closed: false, max_calls: None, n_calls: 0 }
    }

    /// Close the reader once its first call completes, as `ToolSplitter::at_most_one_call` does.
    pub fn at_most_one_call(&mut self) {
        self.max_calls = Some(1);
    }

    /// Whether the reply has ended: DeepSeek's block is closed, or the cap on calls is reached.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Feed more text; returns the text that is now known to be plain content and the calls completed by it.
    pub fn push(&mut self, text: &str) -> (String, Vec<ToolCall>) {
        let (mut out, mut calls) = (String::new(), Vec::new());
        if self.closed {
            return (out, calls);
        }
        self.buf.push_str(text);
        while !self.closed {
            let more = match self.at {
                At::Text => self.text(&mut out),
                At::AfterBare => self.after_bare(),
                At::Block => self.block(),
                At::Call { open, close, from } => self.call(open, close, from, &mut out, &mut calls),
            };
            if !more {
                return (out, calls);
            }
        }
        self.buf.clear(); // what follows the end is not part of this reply
        (out, calls)
    }

    /// Give out the text before the next call. False when the rest of it is still to come, as in the functions below.
    fn text(&mut self, out: &mut String) -> bool {
        let (at, form) = match self.heads.scan(self.buf.as_bytes()) {
            Scan::Opens { at, form } => (at, form),
            other => {
                // hold back what may still become a call's head, and the blanks before it, which are then a separator
                let end = if let Scan::Maybe(at) = other { at } else { self.buf.len() };
                let cut = self.buf[..end].trim_end().len();
                out.extend(self.buf.drain(..cut));
                return false;
            }
        };
        let open = self.calls.layout.openings()[form];
        out.push_str(self.buf[..at].trim_end());
        let (taken, next) = match self.calls.layout {
            Layout::Dsml => (open.len(), At::Block),
            // without its outer marker a call begins with its function's tag, which names it
            Layout::FunctionBlock if open != self.syntax.open => (0, At::Call { open: "", close: FUNCTION_END, from: 0 }),
            Layout::MiniCpm5 { .. } => (open.len(), At::Call { open, close: FUNCTION_END, from: 0 }),
            _ => (open.len(), At::Call { open, close: CALL_END, from: 0 }),
        };
        self.buf.drain(..at + taken);
        self.at = next;
        true
    }

    fn after_bare(&mut self) -> bool {
        let rest = self.buf.trim_start();
        if let Some(rest) = rest.strip_prefix(CALL_END) {
            self.buf = rest.to_string();
        } else if CALL_END.starts_with(rest) {
            return false;
        }
        self.at = At::Text;
        true
    }

    fn block(&mut self) -> bool {
        let rest = self.buf.strip_prefix(BLOCK).unwrap_or(&self.buf).trim_start_matches('\n');
        if rest.starts_with(BLOCK_END) {
            self.closed = true;
        } else if let Some(call) = rest.strip_prefix(INVOKE) {
            self.buf = call.to_string();
            self.at = At::Call { open: INVOKE, close: INVOKE_END, from: 0 };
        } else {
            return false;
        }
        true
    }

    /// Read a call up to the first closing marker at which it is whole.
    fn call(
        &mut self,
        open: &'static str,
        close: &'static str,
        from: usize,
        out: &mut String,
        calls: &mut Vec<ToolCall>,
    ) -> bool {
        let Some(end) = self.buf[from..].find(close).map(|i| from + i) else {
            // the marker may be cut at the end of the text
            let from = from.max(self.buf.len() - partial_marker(&self.buf, close));
            self.at = At::Call { open, close, from };
            return false;
        };
        let found = self.read(&self.buf[..end], open.is_empty());
        if let Found::Part = found {
            self.at = At::Call { open, close, from: end + 1 };
            return true;
        }
        let call: String = self.buf.drain(..end + close.len()).collect();
        self.at = match self.calls.layout {
            Layout::Dsml => At::Block,
            _ if open.is_empty() => At::AfterBare,
            _ => At::Text,
        };
        if let Found::Call(call) = found {
            calls.push(call);
            self.n_calls += 1;
            self.closed = self.max_calls.is_some_and(|m| self.n_calls >= m);
        } else {
            out.push_str(open);
            out.push_str(&call);
        }
        true
    }

    /// What `call`, the text from a call's opening to a closing marker, is. `bare`: it stands without its outer marker.
    fn read(&self, call: &str, bare: bool) -> Found {
        let layout = self.calls.layout;
        let head = match layout {
            Layout::FunctionBlock => call.trim_start_matches('\n').strip_prefix("<function=").and_then(|c| c.split_once('>')),
            Layout::Glm => Some(call.split_at(call.find(['<', '\n']).unwrap_or(call.len()))),
            _ => call.split_once("\">"),
        };
        let strict = head.and_then(|(name, rest)| {
            let tool = self.calls.tools.iter().find(|t| t.name == name)?;
            Some((name, tool.strict.as_ref()?, rest))
        });
        if let Some((name, params, rest)) = strict {
            let end = if layout == Layout::FunctionBlock && !bare { FUNCTION_END } else { "" };
            let whole = |rest: &str| rest.strip_prefix(end).is_some_and(|r| r.trim_start_matches('\n').is_empty());
            return match arguments(layout, params, rest) {
                Some((arguments, rest)) if whole(rest) => Found::Call(ToolCall { name: name.to_string(), arguments }),
                _ => Found::Part,
            };
        }
        let parsed = match layout {
            // the marker stands in a section of a value
            Layout::MiniCpm5 { .. } if outside_cdata(&format!("{call}{FUNCTION_END}"), FUNCTION_END) != Some(call.len()) => {
                return Found::Part
            }
            // these parsers begin at the attributes of the opening tag
            Layout::MiniCpm5 { .. } | Layout::Dsml => (self.syntax.parse)(&format!(" name=\"{call}"), &self.schemas),
            _ => (self.syntax.parse)(call, &self.schemas),
        };
        parsed.map_or(Found::Text, Found::Call)
    }

    /// End of the text: a call that is not whole is text, as written.
    pub fn finish(&mut self) -> (String, Vec<ToolCall>) {
        let rest = std::mem::take(&mut self.buf);
        let text = match std::mem::replace(&mut self.at, At::Text) {
            _ if self.closed => String::new(),
            At::Text | At::AfterBare => rest,
            At::Call { open, .. } => format!("{open}{rest}"),
            At::Block if self.n_calls == 0 => format!("{}{rest}", self.calls.layout.openings()[0]),
            // the block's end is cut
            At::Block if BLOCK_END.starts_with(rest.trim_start_matches('\n')) => String::new(),
            At::Block => rest,
        };
        (text, Vec::new())
    }
}
