## Bug fixes

- The `community-intake` licence-header check no longer fails a pull request because one of its files is too large
  for GitHub to return as a diff. Such a file now gets a FLAG for a maintainer to read for licence headers and
  third-party material. A readable file with a licence that is not accepted still fails, and so does a file list
  entry the API returns in an unexpected shape.
