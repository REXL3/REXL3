## New features and improvements
- **A profile leaves with notice.** It is announced, stays for at least one release and 30 days, and then is in no new build. Its last
  release stays installable. `CONTRIBUTING.md` section 11.7 has the rule, `updates/leaving.json` the list; it is empty today.
- `rexl3-update.sh check` and `install` name a profile that is leaving and what to use instead. When a switch would lose one that ran on
  this machine, `install` asks first; `--yes` answers where nobody can type.
