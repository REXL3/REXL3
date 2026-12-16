//! The advanced stages' command lines: `--name VALUE` options and `--flag` switches, checked against what each command
//! accepts, with `--help` printing the command's own text.

use std::collections::BTreeMap;

pub struct Args {
    values: BTreeMap<String, Vec<String>>,
    flags: Vec<String>,
}

/// What parsing found: the arguments, or a help request.
pub enum Parsed {
    Args(Args),
    Help,
}

impl Args {
    /// `options` take a value (repeatable), `switches` do not.
    pub fn parse(argv: impl Iterator<Item = String>, options: &[&str], switches: &[&str]) -> Result<Parsed, String> {
        let mut values: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut flags = Vec::new();
        let mut it = argv;
        while let Some(a) = it.next() {
            if a == "-h" || a == "--help" {
                return Ok(Parsed::Help);
            }
            let name = a.strip_prefix("--").ok_or_else(|| format!("unexpected argument `{a}`"))?;
            if options.contains(&name) {
                let v = it.next().ok_or_else(|| format!("--{name} needs a value"))?;
                values.entry(name.to_string()).or_default().push(v);
            } else if switches.contains(&name) {
                flags.push(name.to_string());
            } else {
                return Err(format!("unknown option {a}"));
            }
        }
        Ok(Parsed::Args(Args { values, flags }))
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name).and_then(|v| v.last()).map(String::as_str)
    }
    pub fn all(&self, name: &str) -> Vec<&str> {
        self.values.get(name).map(|v| v.iter().map(String::as_str).collect()).unwrap_or_default()
    }
    pub fn need(&self, name: &str) -> Result<&str, String> {
        self.get(name).ok_or_else(|| format!("--{name} is required"))
    }
    pub fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }
    pub fn num<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.get(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("--{name}: `{v}` is not a number")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(v: &[&str]) -> Result<Parsed, String> {
        Args::parse(v.iter().map(|s| s.to_string()), &["out", "row"], &["dry-run"])
    }

    #[test]
    fn options_switches_and_errors() {
        let Ok(Parsed::Args(a)) = p(&["--out", "x", "--row", "a", "--row", "b", "--dry-run"]) else { panic!() };
        assert_eq!(a.get("out"), Some("x"));
        assert_eq!(a.all("row"), ["a", "b"]);
        assert!(a.flag("dry-run") && a.need("missing").is_err());
        assert!(matches!(p(&["--help"]), Ok(Parsed::Help)));
        assert_eq!(p(&["--bogus"]).err().unwrap(), "unknown option --bogus");
        assert_eq!(p(&["--out"]).err().unwrap(), "--out needs a value");
    }
}
