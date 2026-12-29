deriva: train, save and use Deriva models from a terminal
==========================================================

This archive holds the `deriva` command-line program, built from the Deriva
course (https://prk-jr.github.io/deriva/), where every line of it is
written and explained. Source: https://github.com/prk-Jr/deriva

Contents
  deriva (deriva.exe on Windows)   the program
  iris.csv                         a small data set to try it on
  LICENSE-MIT, LICENSE-APACHE      the program's licence (MIT OR Apache-2.0)
  THIRD-PARTY-LICENSES.txt         licences of the crates compiled into it

Try it (from this folder; on Windows write .\deriva instead of ./deriva)

  ./deriva --help
  ./deriva train-tabular iris.csv --out iris.model
  ./deriva predict-tabular iris.model iris.csv
  ./deriva inspect iris.model

  ./deriva make-shapes --out shapes.txt
  ./deriva train-images shapes.txt --out shapes.model
  ./deriva predict-images shapes.model shapes.txt

  ./deriva train-text corpus.txt --out text.model      (any UTF-8 text file)
  ./deriva generate text.model --prompt "The "

Exit status: 0 on success, 1 if a command fails, 2 for a usage error.
Results go to standard output, problems to standard error.

macOS: the program is not notarized. If macOS refuses to open it after a
download from a browser, remove the quarantine flag once:

  xattr -d com.apple.quarantine ./deriva

Linux: the binaries need glibc 2.35 or newer (Ubuntu 22.04, Debian 12,
Fedora 36 or later).
