//! Where a call opens in the text of a reply: at its whole head, up to the name of a function the request offers. The rule ([`super::CallRule`])
//! and the reader ([`super::Reader`]) both go by it.
//!
//! A marker alone opens nothing: a reply may explain the markup (`<tool_call>` in a sentence, `<function=NAME>` in a parser), and holding it
//! from there would make a call the model never meant. DeepSeek's marker is the exception. It is no text a reply writes for another reason,
//! and the model does write it in more than one spelling, which the hold puts right.
use crate::tool_choice::Layout;

/// A part of a call's head.
#[derive(Clone, Copy)]
enum Part {
    Text(&'static str),
    /// A line break that may be left out.
    Break,
    /// The name of an offered function.
    Name,
    /// The head has ended when a tag or a blank follows; without it a name may be the beginning of a longer one.
    TagOrBlank,
}
use Part::*;

/// The heads of a request's calls.
pub struct Heads {
    /// One for each of [`Layout::openings`], in that order.
    forms: Vec<Vec<Part>>,
    names: Vec<String>,
}

/// What a text holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scan {
    /// The head of a call begins at byte `at`; `form` is its place in [`Layout::openings`].
    Opens {
        at: usize,
        form: usize,
    },
    /// The text ends in what may become a head; it begins at this byte.
    Maybe(usize),
    No,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Match {
    No,
    Part,
    Whole,
}

impl Heads {
    pub fn new<'a>(layout: Layout, names: impl Iterator<Item = &'a str>) -> Self {
        let marker = Text("<tool_call>");
        let forms = match layout {
            Layout::FunctionBlock => {
                vec![vec![marker, Break, Text("<function="), Name, Text(">")], vec![Text("<function="), Name, Text(">")]]
            }
            Layout::Glm => vec![vec![marker, Name, TagOrBlank]],
            Layout::Dsml => vec![vec![Text(layout.openings()[0])]],
            Layout::MiniCpm5 { .. } => vec![vec![Text(layout.openings()[0]), Name, Text("\">")]],
            // its calls are found by a token
            Layout::Mistral { .. } => vec![],
        };
        debug_assert_eq!(forms.len(), layout.openings().len());
        Self { forms, names: names.map(str::to_string).collect() }
    }

    /// The first head in `text`.
    pub fn scan(&self, text: &[u8]) -> Scan {
        for (at, _) in text.iter().enumerate().filter(|&(_, &b)| b == b'<') {
            for (form, parts) in self.forms.iter().enumerate() {
                match self.is_at(parts, &text[at..]) {
                    Match::Whole => return Scan::Opens { at, form },
                    Match::Part => return Scan::Maybe(at),
                    Match::No => {}
                }
            }
        }
        Scan::No
    }

    /// Whether `text` begins with a head of these `parts`, or is the beginning of one.
    fn is_at(&self, parts: &[Part], text: &[u8]) -> Match {
        let Some((part, parts)) = parts.split_first() else { return Match::Whole };
        let after = |lit: &[u8]| match text.strip_prefix(lit) {
            Some(rest) => self.is_at(parts, rest),
            None if lit.starts_with(text) => Match::Part,
            None => Match::No,
        };
        match part {
            Text(lit) => after(lit.as_bytes()),
            Break => self.is_at(parts, text.strip_prefix(b"\n").unwrap_or(text)),
            Name => self.names.iter().map(|n| after(n.as_bytes())).max().unwrap_or(Match::No),
            TagOrBlank => match text.first() {
                None => Match::Part,
                Some(b) if *b == b'<' || b.is_ascii_whitespace() => self.is_at(parts, text),
                Some(_) => Match::No,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINICPM5: Layout = Layout::MiniCpm5 { function: 1, end_function: 2, param: 3, end_param: 4 };

    #[test]
    fn a_call_opens_at_its_whole_head_and_a_text_about_calls_opens_none() {
        let f = |layout| Heads::new(layout, ["get", "get_weather"].into_iter());
        let opens = |at, form| Scan::Opens { at, form };
        for (layout, text, want) in [
            (Layout::FunctionBlock, "a <tool_call>\n<function=get>", opens(2, 0)),
            (Layout::FunctionBlock, "<tool_call><function=get_weather>\n", opens(0, 0)),
            (Layout::FunctionBlock, "say <tool_call> then <function=get>", opens(21, 1)),
            (Layout::FunctionBlock, "<tool_call>\n<function=get", Scan::Maybe(0)),
            (Layout::FunctionBlock, "the tag `<tool_call>` and `</tool_call>`", Scan::No),
            (Layout::FunctionBlock, "<tool_call>\n{\"name\": \"get\"", Scan::No),
            (Layout::FunctionBlock, "r'<function=(\\w+)>' or <function=name> or <function=...>", Scan::No),
            (Layout::FunctionBlock, "3 < 5 <", Scan::Maybe(6)),
            (Layout::Glm, "<tool_call>get", Scan::Maybe(0)),
            (Layout::Glm, "<tool_call>get<arg_key>", opens(0, 0)),
            (Layout::Glm, "<tool_call>get_weather\n", opens(0, 0)),
            (Layout::Glm, "<tool_call>get_it<arg_key>", Scan::No),
            (Layout::Glm, "<tool_call>` opens a call", Scan::No),
            (Layout::Dsml, "x<｜DSML｜", opens(1, 0)),
            (MINICPM5, "<function name=\"get\">", opens(0, 0)),
            (MINICPM5, "<function name=\"get", Scan::Maybe(0)),
            (MINICPM5, "<function name=\"area\"> or <function>", Scan::No),
        ] {
            assert_eq!(f(layout).scan(text.as_bytes()), want, "{layout:?} {text:?}");
        }
    }
}
