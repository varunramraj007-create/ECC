"""Offline command explainer.

A curated knowledge base for the tools a CS / embedded student actually uses.
Everything here is static data plus a small parser - no network, no LLM, no
subprocess.  That is deliberate:

* it works with the terminal offline,
* the answer is instant (< 1 ms) so it can be shown inline,
* and nothing the user types ever leaves the machine.

Coverage is deliberately uneven: commands that appear in a student's shell
history get full flag documentation; exotic flags do not.  Anything the parser
cannot attribute is reported as unknown rather than guessed at.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ecc.core.logging_setup import redact

# --------------------------------------------------------------------- model


@dataclass(frozen=True)
class FlagDoc:
    """One flag or option.

    ``known`` means the flag was found in *this command's* table.  ``source``
    names the command a borrowed description came from, so the view can say
    "-x (as used by `git show`)" rather than implying certainty.
    """

    flag: str
    description: str
    takes_value: bool = False
    known: bool = True
    source: str = ""

    def render(self) -> str:
        if not self.description:
            return f"{self.flag} (not in the knowledge base)"
        borrowed = f" [as in `{self.source}`]" if self.source and self.source != self.flag else ""
        return f"{self.flag} - {self.description}{borrowed}"


@dataclass
class Explanation:
    """What a command line does, written for a student."""

    command: str
    summary: str
    purpose: str
    flags: list[FlagDoc]
    risks: list[str]
    see_also: list[str]
    category: str
    #: One line per pipeline stage, e.g. ``"grep selects matching lines"``.
    stages: list[str] = field(default_factory=list)
    #: Non-flag arguments, in order.
    arguments: list[str] = field(default_factory=list)
    #: Flags that matched nothing in the knowledge base.
    unknown: list[str] = field(default_factory=list)
    #: Commands in the line that are not in the knowledge base.
    unknown_commands: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: False when even the leading command is unrecognised.
    recognized: bool = True

    @property
    def risk_level(self) -> str:
        """``"critical"`` | ``"warning"`` | "safe" - drives UI colouring."""
        for entry in self.risks:
            if entry.startswith("!"):
                return "critical"
        return "warning" if self.risks else "safe"

    @property
    def dangerous(self) -> bool:
        return bool(self.risks)

    def as_text(self) -> str:
        """Plain-text rendering, used by the view and the CLI smoke test."""
        lines = [self.summary, "", self.purpose]
        if self.stages:
            lines += ["", "Pipeline:"] + [f"  {i}. {s}" for i, s in enumerate(self.stages, 1)]
        if self.arguments:
            lines += ["", "Arguments: " + " ".join(self.arguments)]
        if self.flags:
            lines += ["", "Flags:"]
            lines += [
                f"  {'  ' if f.known else '? '}{f.render()}" for f in self.flags
            ]
        if self.unknown:
            lines += ["", "Unrecognised flags: " + ", ".join(self.unknown)]
        if self.unknown_commands:
            lines += ["", "Unrecognised commands: " + ", ".join(self.unknown_commands)]
        if self.notes:
            lines += ["", "Notes:"] + [f"  {n}" for n in self.notes]
        if self.risks:
            lines += ["", "Risks:"]
            lines += [f"  {'!! ' if r.startswith('!') else '- '}{r.lstrip('! ')}" for r in self.risks]
        if self.see_also:
            lines += ["", "See also: " + ", ".join(self.see_also)]
        lines += ["", f"Category: {self.category}"]
        return "\n".join(lines)


@dataclass(frozen=True)
class CommandDoc:
    """Knowledge-base entry for one command (or one ``tool subcommand``)."""

    name: str
    summary: str
    purpose: str
    category: str
    flags: dict[str, str] = field(default_factory=dict)
    value_flags: frozenset[str] = frozenset()
    examples: tuple[str, ...] = ()
    see_also: tuple[str, ...] = ()
    risks: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def _doc(
    name: str,
    summary: str,
    purpose: str,
    category: str,
    flags: dict[str, str] | None = None,
    value_flags: Iterable[str] = (),
    examples: Iterable[str] = (),
    see_also: Iterable[str] = (),
    risks: Iterable[str] = (),
    notes: Iterable[str] = (),
) -> CommandDoc:
    return CommandDoc(
        name=name,
        summary=summary,
        purpose=purpose,
        category=category,
        flags=dict(flags or {}),
        value_flags=frozenset(value_flags),
        examples=tuple(examples),
        see_also=tuple(see_also),
        risks=tuple(risks),
        notes=tuple(notes),
    )


# ------------------------------------------------------------------ the base

#: Command knowledge.  Lookup tries the longest matching prefix, so
#: ``"git rebase"`` wins over ``"git"`` for ``git rebase -i HEAD~5``.
_COMMANDS: tuple[CommandDoc, ...] = (
    # ---------------------------------------------------------------- git
    _doc("git", "Distributed version control system", "Records snapshots (commits) of your project. Each commit has a parent, so history is a graph of snapshots. Most subcommands run against the working tree in the current directory - that is why every git command is run from the project root.", "git",
         flags={"--version": "print the installed version", "-C <dir>": "run as if started in <dir>",
                "--no-pager": "never page output", "--paginate": "send output through a pager"},
         examples=("git status", "git log --oneline --graph"),
         see_also=("git status", "git log", "git diff", "git commit", "git rebase", "git push")),
    _doc("git status", "Show the working tree state", "Compares HEAD (your last commit) against the index (staging area) against the files on disk. Three columns: staged / unstaged / untracked. Run it constantly - it is the answer to \"what have I actually changed?\"", "git",
         flags={"-s": "short format, one line per file", "--porcelain": "machine readable, stable across versions",
                "-b": "also show the branch and ahead/behind counts", "-uall": "list every untracked file, not just directories",
                "--ignored": "also show files excluded by .gitignore"},
         examples=("git status -sb",),
         see_also=("git diff", "git add", "git commit", "git log")),
    _doc("git add", "Stage files for the next commit", "The staging area (index) is a draft of your next commit. `git add file` copies the current on-disk version into the draft; `git add .` stages everything under the current directory; `git add -p` lets you stage individual hunks.", "git",
         flags={".: ": "stage everything in the current directory", "-A": "stage additions, edits and deletions across the whole tree",
                "-p": "interactive: pick hunk by hunk", "-u": "stage modified/deleted tracked files only",
                "-f": "force-add a file that .gitignore excludes"},
         risks=("`git add .` also stages files you did not mean to commit; check `git status` first.",),
         examples=("git add -A", "git add -p main.c"),
         see_also=("git commit", "git restore", "git status")),
    _doc("git commit", "Record the staged changes as a new commit", "Creates a snapshot of the index. The commit points at its parent commit, forming history. Write the subject line in the imperative mood (\"Add ADC reader\") and keep it under ~72 characters.", "git",
         flags={"-m <msg>": "commit message (repeat -m for a subject and a body)",
                "-a": "stage tracked modifications and deletions, then commit",
                "--amend": "replace the previous commit (rewrites history - only if not pushed)",
                "--no-verify": "skip pre-commit hooks", "-s": "add a Signed-off-by trailer (DCO)",
                "--fixup <sha>": "make this commit an amend-style fixup of <sha>"},
         notes=("Amending after pushing rewrites public history; use `git push --force-with-lease` if you must.",),
         examples=("git commit -m \"Fix off-by-one in ring buffer\"", "git commit -a"),
         see_also=("git add", "git log", "git rebase", "git push")),
    _doc("git log", "Show commit history", "Walks the commit graph from HEAD backwards. The default is one commit per line, newest first, with author, date and subject.", "git",
         flags={"--oneline": "short sha + subject only", "--graph": "draw the branch graph",
                "--all": "include every branch, not just HEAD", "-n <n>": "show <n> commits",
                "-p": "show the diff of each commit", "--stat": "show files changed per commit",
                "--author=<pat>": "filter by author", "--grep=<pat>": "filter by message text",
                "--since=<date>": "only commits after a date", "--follow": "follow a file across renames"},
         examples=("git log --oneline --graph --all -n 20", "git log -p -- src/main.c"),
         see_also=("git show", "git blame", "git diff", "git reflog")),
    _doc("git diff", "Show changes between commits, or staged vs working tree", "The workhorse of review. With no arguments it compares the index to the working tree (unstaged changes); `--cached` compares HEAD to the index (staged changes).", "git",
         flags={"--staged": "staged changes only (same as --cached)", "-U<n>": "n lines of context",
                "--stat": "summary instead of full patch", "--name-only": "list changed paths only",
                "<ref>..<ref>": "diff between two refs", "--word-diff": "highlight changed words"},
         examples=("git diff --staged", "git diff HEAD~1 -- src"),
         see_also=("git status", "git add", "git show", "git blame")),
    _doc("git rebase", "Replay commits on top of another base", "Copies each commit from the current branch onto <upstream>, producing new commits with new SHAs. Linear history, but **rewrites history**: never rebase a branch someone else has pulled.", "git",
         flags={"-i": "interactive: edit the todo list to reorder, squash, fixup, reword or drop commits",
                "--continue": "resume after resolving a conflict", "--abort": "give up and restore the original branch",
                "--onto <newbase> <upstream> <branch>": "move a branch onto a different base",
                "--autosquash": "automatically place fixup! commits after their target"},
         risks=("`git rebase` rewrites commit SHAs - collaborators must pull or reset after you force-push.",),
         notes=("In the todo list: `pick` keep, `squash` merge and edit the message, `fixup` merge keeping the message, `drop` discard, `reword` change the message, `edit` stop to amend.",),
         examples=("git rebase -i HEAD~5", "git rebase --continue"),
         see_also=("git merge", "git cherry-pick", "git log", "git reflog")),
    _doc("git push", "Send local commits to a remote", "Uploads local refs to the remote and updates remote-tracking branches. Requires an upstream; `-u` sets it on the first push.", "git",
         flags={"-u": "set the upstream tracking branch", "--force-with-lease": "force, but only if the remote is where you left it",
                "--force": "overwrite the remote regardless of its state", "--tags": "push tags too",
                "--dry-run": "show what would happen", "--all": "push every branch", "--delete": "delete the remote ref"},
         risks=("`git push --force` can delete other people's commits that you have not fetched. Prefer `--force-with-lease`.",),
         examples=("git push -u origin main",),
         see_also=("git fetch", "git pull", "git remote", "git rebase")),
    _doc("git pull", "Fetch and integrate a remote branch", "Does a fetch then a merge (or rebase with `--rebase`). Conflicts are resolved by editing the files and running `git add` then `git rebase --continue`.", "git",
         flags={"--rebase": "replay your commits on top instead of merging", "--ff-only": "refuse if a merge is needed",
                "--no-ff": "always create a merge commit", "--rebase-merges": "preserve merge commits while rebasing",
                "--autostash": "stash local changes and restore them after"},
         examples=("git pull --rebase --autostash",),
         see_also=("git fetch", "git merge", "git push", "git rebase")),
    _doc("git fetch", "Download commits without changing your working tree", "Safe, network-only. Updates remote-tracking refs so `git log --all` sees the remote history. Nothing local is modified.", "git",
         flags={"--all": "fetch every configured remote", "--prune": "delete remote-tracking refs for deleted branches",
                "--depth <n>": "shallow clone of n commits", "--tags": "fetch tags as well"},
         examples=("git fetch --all --prune",),
         see_also=("git pull", "git remote", "git log")),
    _doc("git clone", "Copy a remote repository locally", "Creates a working directory with the full history and a `origin` remote.", "git",
         flags={"--depth <n>": "shallow clone (faster, but limits history)", "--branch <b>": "check out a specific branch",
                "--single-branch": "track only one branch", "--recursive": "also clone submodules", "--bare": "no working tree"},
         examples=("git clone --depth 1 https://github.com/user/repo",),
         see_also=("git fetch", "git remote", "git pull")),
    _doc("git branch", "List, create or delete branches", "A branch is just a movable pointer to a commit, so creating one is instant and free.", "git",
         flags={"-a": "list local and remote-tracking branches", "-r": "remote branches only",
                "-d": "delete (safe: refuses if unmerged)", "-D": "delete even if unmerged",
                "-M": "rename the current branch", "--show-current": "print the current branch name"},
         risks=("`git branch -D` discards commits that were never merged; check `git log <branch>` first.",),
         examples=("git switch -c feature/adc",),
         see_also=("git switch", "git merge", "git checkout")),
    _doc("git switch", "Change the working tree to another branch", "The modern replacement for `git checkout`; refuses to switch when it would lose uncommitted changes.", "git",
         flags={"-c <name>": "create the branch and switch to it", "-C <name>": "force-create and switch",
                "--detach": "check out a commit with no branch attached", "--merge": "carry uncommitted changes across"},
         examples=("git switch -c feature/uart",),
         see_also=("git checkout", "git branch", "git merge", "git restore")),
    _doc("git merge", "Integrate another branch into the current one", "Finds the common ancestor and applies the changes of the other branch. Fast-forward when possible, otherwise a merge commit. Conflicting files get conflict markers you resolve by hand.", "git",
         flags={"--no-ff": "always create a merge commit (keeps the history readable)",
                "--ff-only": "refuse to create a merge commit", "-m <msg>": "merge commit message",
                "--squash": "stage the result but do not commit", "--abort": "abort a conflicted merge"},
         examples=("git merge --no-ff feature/uart",),
         see_also=("git rebase", "git cherry-pick", "git log")),
    _doc("git stash", "Shelve uncommitted changes temporarily", "Stores the working tree in a commit object and restores it to a clean state, so you can switch branches or pull.", "git",
         flags={"push": "stash (the default)", "pop": "apply the newest stash and drop it", "list": "show the stash stack",
                "apply": "apply without dropping", "-u": "also stash untracked files", "-m <msg>": "label the entry"},
         examples=("git stash push -m \"wip uart\"", "git stash pop"),
         see_also=("git restore", "git reset", "git status")),
    _doc("git reset", "Move the current branch to a commit", "`--soft` keeps the index, `--mixed` (default) resets the index, `--hard` also resets the working tree.", "git",
         flags={"--soft": "move HEAD only", "--mixed": "move HEAD and reset the index",
                "--hard": "move HEAD, index and working tree (destroys uncommitted work)",
                "<ref>": "commit to move to", "<file>": "unstage a single file (mixed mode)"},
         risks=("`git reset --hard` discards uncommitted changes permanently. `git stash` first if unsure.",),
         examples=("git reset --soft HEAD~1",),
         see_also=("git reflog", "git stash", "git revert", "git restore")),
    _doc("git checkout", "Switch branches or restore files", "Dual purpose: change branch, or restore a path from the index/HEAD. `git switch` is preferred for changing branch.", "git",
         flags={"-b <name>": "create the branch and switch", "-B": "force-create and switch",
                "-- <path>": "restore paths from the index", "<ref> -- <path>": "restore paths from a commit"},
         risks=("`git checkout -- .` throws away every uncommitted change in the working tree.",),
         examples=("git checkout main", "git checkout -- src/main.c"),
         see_also=("git switch", "git restore", "git reset")),
    _doc("git restore", "Restore working tree files", "The explicit, less dangerous counterpart to `git checkout --`.", "git",
         flags={"--staged": "unstage a file", "--source <ref>": "restore from a commit instead of the index",
                "--worktree": "restore the working tree (default)", "-- <path>": "restrict to paths"},
         examples=("git restore src/main.c", "git restore --staged src/main.c"),
         see_also=("git checkout", "git reset", "git stash")),
    _doc("git show", "Show a commit, tag or blob in detail", "Like `git log -p` but for exactly one object.", "git",
         flags={"--stat": "files changed summary", "-p": "full patch (default for commits)", "--name-only": "paths only",
                "<ref>": "commit sha, tag or ref"},
         examples=("git show HEAD~1",),
         see_also=("git log", "git diff", "git blame")),
    _doc("git blame", "Show who last changed each line", "Walks history per line and reports the commit that introduced it. Invaluable for \"who broke this and when\".", "git",
         flags={"-L <a>,<b>": "restrict to a line range", "-w": "ignore whitespace-only changes",
                "--porcelain": "machine readable output", "-C": "follow code that moved between files"},
         examples=("git blame -L 40,60 src/main.c",),
         see_also=("git log", "git show", "git diff")),
    _doc("git cherry-pick", "Apply the changes of specific commits", "Copies individual commits onto the current branch. Each cherry-pick creates a *new* commit with a new SHA.", "git",
         flags={"-n": "apply without committing", "-x": "record the source sha in the message",
                "--abort": "abort after a conflict", "<sha>": "commits to apply, in order"},
         examples=("git cherry-pick -x a1b2c3d",),
         see_also=("git rebase", "git revert", "git merge")),
    _doc("git revert", "Create a commit that undoes earlier commits", "The safe undo: it adds a new commit rather than rewriting history.", "git",
         flags={"--no-edit": "use the default message", "-n": "stage the undo without committing",
                "<sha>": "commit to undo"},
         examples=("git revert --no-edit HEAD~1",),
         see_also=("git reset", "git log", "git cherry-pick")),
    _doc("git reflog", "Local record of every HEAD and branch movement", "Your safety net: even a reset or a bad rebase can be undone by returning to a reflog sha.", "git",
         flags={"--date=iso": "absolute timestamps", "-n <n>": "how many entries", "<ref>": "reflog of one branch"},
         examples=("git reflog -n 10",),
         see_also=("git reset", "git rebase", "git log")),
    _doc("git remote", "Manage the list of remotes", "A remote is a named URL (origin is the convention for the clone you came from).", "git",
         flags={"-v": "list with URLs", "add <name> <url>": "add a remote", "remove <name>": "remove it",
                "set-url <name> <url>": "change its URL", "show <name>": "detail one remote"},
         examples=("git remote -v",),
         see_also=("git fetch", "git push", "git clone")),
    _doc("git config", "Read or write git configuration", "Three scopes: system, global (`~/.gitconfig`) and local (`.git/config`). Local wins.", "git",
         flags={"--global": "the user-wide config", "--local": "this repository only", "--list": "show everything",
                "--get <key>": "read one value", "--unset <key>": "remove one value",
                "user.name": "the author name used in commits", "user.email": "the author email"},
         examples=("git config --global user.name \"Varun\"",),
         see_also=("git remote", "git log")),
    _doc("git init", "Create a new repository in a directory", "Writes a `.git` directory; the working tree becomes the repository. Cheapest possible start.", "git",
         flags={"-b <name>": "name the initial branch (e.g. main)", "--bare": "repository without a working tree"},
         examples=("git init -b main",),
         see_also=("git add", "git commit", "git status")),
    _doc("git clean", "Delete untracked files", "Removes files git does not know about. The most easily regretted command in this list.", "git",
         flags={"-n": "dry run - only list what would be deleted", "-d": "also remove untracked directories",
                "-f": "actually delete", "-x": "also remove ignored files"},
         risks=("`git clean -fdx` deletes every untracked *and* ignored file, including build artefacts you wanted. Always run with `-n` first.",),
         examples=("git clean -nd",),
         see_also=("git reset", "git stash", "git status")),
    # -------------------------------------------------------------- python
    _doc("python", "Run the Python interpreter", "Starts an interactive REPL or runs a script. `python -m <module>` runs a module as a script, which is how most tools are invoked.", "python",
         flags={"-V": "print the version and exit", "-c <code>": "run a single statement",
                "-m <module>": "run a library module as a script", "-u": "unbuffered output (streams immediately)",
                "-i": "drop into the REPL after running the script", "-v": "verbose import tracing",
                "-O": "disable assertions", "-W ignore": "silence warnings"},
         examples=("python -m pytest -q", "python -m http.server 8000"),
         see_also=("pip install", "pytest", "python3")),
    _doc("python3", "Python 3 interpreter (POSIX name)", "On Linux/macOS `python` may still be Python 2; `python3` is unambiguous.", "python",
         see_also=("python", "pip3")),
    _doc("pip", "Install and manage Python packages", "Resolves dependencies from PyPI and installs them into the active interpreter. Always pair it with the same interpreter you run code with (`python -m pip`) so packages land in the right site-packages.", "python",
         flags={"install <pkg>": "install a package", "-r <file>": "install everything in requirements.txt",
                "uninstall <pkg>": "remove it", "list": "show installed packages", "--upgrade": "upgrade",
                "-U <pkg>": "upgrade one package", "--user": "install into the user site",
                "-e .": "editable install of the current directory", "--dry-run": "report without installing",
                "--force-reinstall": "reinstall even if present"},
         notes=("`pip install -e .` is the right install for a library you are developing; changes to the source are picked up immediately.",),
         examples=("python -m pip install -r requirements.txt", "pip list --outdated"),
         see_also=("python -m pip", "python -m venv", "pytest")),
    _doc("pip3", "pip for Python 3", "POSIX name for pip.", "python",
         see_also=("pip",)),
    _doc("pip install", "Install packages into the active interpreter", "Downloads a wheel or sdist, resolves the dependency graph and writes into site-packages.", "python",
         flags={"<pkg>": "package name (optionally pkg==1.2.3)", "-r <file>": "requirements file",
                "-e <dir>": "editable install", "--upgrade": "upgrade if already present",
                "--no-cache-dir": "ignore the download cache", "--user": "user site"},
         notes=("Prefer a virtual environment (`python -m venv .venv`) over `--user`; it keeps projects isolated.",),
         examples=("pip install requests",),
         see_also=("pip", "python -m venv")),
    _doc("pytest", "Run Python tests", "Discovers `test_*.py` / `*_test.py`, runs the tests and reports pass/fail with tracebacks.", "python",
         flags={"-q": "quiet output", "-x": "stop at the first failure", "-k <expr>": "select tests by name",
                "-m <marker>": "select by marker", "--lf": "rerun the last failures",
                "--cov": "measure coverage", "-s": "do not capture stdout", "--durations=10": "slowest tests"},
         examples=("pytest -q -x --cov",),
         see_also=("python -m pytest", "python -m pip")),
    _doc("ruff", "Fast Python linter and formatter", "Checks style and many bug classes in milliseconds; can also reformat.", "python",
         flags={"check .": "lint only", "format .": "reformat files", "--fix": "apply safe fixes",
                "format --check": "verify formatting without writing"},
         examples=("ruff check . --fix",),
         see_also=("python", "mypy")),
    _doc("python -m venv", "Create a virtual environment", "Builds a private interpreter + site-packages in `.venv`. Activate it (`source .venv/bin/activate` or `.venv\\Scripts\\activate`) and every `python`/`pip` in the shell points at the project.", "python",
         flags={".venv": "directory name", "--system-site-packages": "also see the system packages"},
         examples=("python -m venv .venv",),
         see_also=("pip", "python")),
    # ----------------------------------------------------------------- pip/npm
    _doc("npm", "Node package manager and script runner", "Installs packages from the npm registry and runs the scripts in package.json.", "npm",
         flags={"install": "install everything in package.json", "install <pkg>": "add a dependency",
                "install -D <pkg>": "add a dev dependency", "uninstall <pkg>": "remove one",
                "run <script>": "run a package.json script", "ci": "clean install, exactly per lockfile",
                "test": "run the test script", "start": "run the start script", "audit": "list vulnerabilities"},
         examples=("npm ci", "npm run build"),
         see_also=("node", "npx")),
    _doc("npx", "Run a package binary without installing it", "Downloads (if needed) and executes a package executable straight from the registry.", "npm",
         examples=("npx create-vite app --template react-ts",),
         see_also=("npm", "node")),
    _doc("node", "Run the Node.js runtime", "Executes a JavaScript file or opens the REPL with no argument.", "npm",
         flags={"--version": "print version", "-e <code>": "evaluate a snippet",
                "--inspect": "start with the debugger attached"},
         examples=("node server.js",),
         see_also=("npm", "npx")),
    # ------------------------------------------------------------ compilers
    _doc("gcc", "The GNU C compiler", "Translates C to an object file or an executable. Errors are diagnostics on stderr with file:line:column, which is why the error text is meant to be read from the top.", "gcc",
         flags={"-o <file>": "output executable name", "-Wall": "enable common warnings",
                "-Wextra": "enable extra warnings", "-g": "add debug info for gdb",
                "-O0": "no optimisation (debug builds)", "-O2": "optimise (release builds)",
                "-std=c17": "select the C standard", "-c": "compile only, do not link",
                "-D<name>=<v>": "define a macro", "-I<dir>": "add an include directory"},
         examples=("gcc -Wall -Wextra -g -O0 main.c -o main",),
         see_also=("g++", "make", "cmake", "gdb")),
    _doc("g++", "The GNU C++ compiler", "Same as gcc but links libstdc++ and understands C++.", "gcc",
         flags={"-std=c++20": "select the C++ standard", "-Wall -Wextra": "warnings",
                "-O2": "optimise", "-g": "debug info", "-o <file>": "output name",
                "-fno-exceptions": "disable exceptions", "-static": "link statically"},
         examples=("g++ -std=c++20 -O2 -Wall main.cpp -o app",),
         see_also=("gcc", "make", "cmake")),
    _doc("clang", "LLVM's C/C++ compiler", "Drop-in alternative to gcc with much better diagnostics; often installed on macOS.", "gcc",
         flags={"-Wall": "warnings", "-Weverything": "everything, including style", "-g": "debug info",
                "-O2": "optimise", "-fsanitize=address": "AddressSanitizer instrumentation"},
         examples=("clang -Wall -g main.c -o main",),
         see_also=("gcc", "g++")),
    _doc("make", "Build using a Makefile", "Reads targets, prerequisites and recipes from a Makefile and runs only what is out of date. The key concept is the timestamp comparison: target newer than prerequisites = up to date.", "gcc",
         flags={"<target>": "build one target", "-j<n>": "run <n> jobs in parallel",
                "-B": "unconditionally rebuild everything", "-n": "dry run, print the commands",
                "clean": "usually a recipe that deletes build output"},
         notes=("`make -j8` on a multi-core machine is usually several times faster; `make -n` shows what would run.",),
         examples=("make -j8", "make clean"),
         see_also=("cmake", "gcc", "g++", "ninja")),
    _doc("cmake", "Generate a build system", "Configures a build directory from CMakeLists.txt and writes Makefiles (or Ninja files). The classic out-of-source flow: configure, then build.", "gcc",
         flags={"-S <dir>": "source directory containing CMakeLists.txt", "-B <dir>": "build directory",
                "-G <gen>": "generator (Unix Makefiles, Ninja)", "-DCMAKE_BUILD_TYPE=Release": "build type",
                "--build <dir>": "build a previously configured directory",
                "--target <t>": "build one target", "-DBUILD_SHARED_LIBS=OFF": "cache variable override"},
         examples=("cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug", "cmake --build build"),
         see_also=("make", "gcc", "g++", "ninja")),
    _doc("ninja", "Fast build runner", "Reads build.ninja produced by CMake; parallel by default and much faster than make on large graphs.", "gcc",
         flags={"-C <dir>": "run in the build directory", "-v": "show full commands", "-t targets": "list targets"},
         examples=("ninja -C build",),
         see_also=("cmake", "make")),
    _doc("gdb", "The GNU debugger", "Runs a program and lets you stop, inspect and step. On Windows this is usually MinGW-w64 gdb.", "gcc",
         flags={"<binary>": "program to debug", "-ex <cmd>": "run a command at start-up",
                "--args <prog> <a>": "pass arguments to the debuggee", "-batch -x <file>": "scripted session"},
         notes=("Key commands: `break main`, `run`, `next`, `step`, `print var`, `bt` (backtrace), `watch var`.",),
         examples=("gdb -ex run -ex bt --args ./main",),
         see_also=("gcc", "g++", "lldb")),
    # -------------------------------------------------------------- embedded
    _doc("arduino-cli", "Arduino command line toolchain", "Compile, upload and manage boards and libraries without the IDE - the tool CI and PlatformIO both use.", "embedded",
         flags={"board listall": "all known boards", "core list": "installed cores",
                "core install <core>": "install a board core", "lib install <lib>": "install a library",
                "compile -f <fqbn> <sketch>": "compile a sketch", "upload -p <port> -b <fqbn>": "upload",
                "monitor -p <port> -b <baud>": "open the serial monitor", "board list": "detected boards",
                "version": "print version and toolchain info"},
         examples=("arduino-cli compile -f esp32:esp32:esp32 blink.ino", "arduino-cli upload -p COM4"),
         notes=("The FQBN (`family:arch:board`) identifies the target precisely; use `arduino-cli board listall` to look them up.",),
         see_also=("platformio", "pio run", "esptool.py", "avrdude")),
    _doc("platformio", "PlatformIO core CLI", "Cross-platform build/upload/debug for microcontrollers, with automatic library and toolchain management.", "embedded",
         flags={"run": "build and upload", "run -t upload": "upload only", "run -t clean": "clean",
                "device list": "serial devices", "lib install <lib>": "install a library",
                "test": "run unit tests on the target", "monitor": "open the device monitor",
                "-b <baud>": "monitor baudrate", "--target <env>": "pick an environment from platformio.ini"},
         examples=("pio run -t upload", "pio device monitor -b 115200"),
         see_also=("pio run", "arduino-cli")),
    _doc("pio run", "Build (and optionally upload) a PlatformIO project", "Reads platformio.ini, resolves the toolchain and libraries, builds under .pio/build/<env>/ and can flash it.", "embedded",
         flags={"-e <env>": "build environment from platformio.ini", "-t <target>": "upload / clean / size",
                "-v": "verbose build output", "-j<n>": "parallel jobs"},
         examples=("pio run -e esp32dev -t upload",),
         see_also=("platformio", "arduino-cli")),
    _doc("pio", "PlatformIO shorthand", "Short alias for the `platformio` binary.", "embedded",
         see_also=("platformio", "pio run")),
    _doc("esptool.py", "ESP32 serial flasher and chip tool", "Used by both `pio` and `arduino-cli upload` to program an ESP32 over UART.", "embedded",
         flags={"--port <port>": "serial port", "write_flash 0x0 <file>": "write a firmware image at an offset",
                "erase_flash": "erase the whole flash", "chip_id": "print the chip and flash info",
                "--baud <n>": "upload speed"},
         examples=("esptool.py --port COM5 chip_id",),
         see_also=("arduino-cli", "platformio")),
    _doc("avrdude", "Program AVR microcontrollers", "Writes an Intel HEX file to an ATmega over ISP/UART. Part of the Arduino AVR toolchain.", "embedded",
         flags={"-p <part>": "target chip (e.g. atmega328p)", "-P <port>": "programmer port",
                "-U flash:w:<hex>:i": "write the hex file to flash", "-b <baud>": "upload baudrate",
                "-F": "use the factory bootloader signature"},
         examples=("avrdude -p m328p -c arduino -P COM3 -U flash:w:firmware.hex:i",),
         see_also=("arduino-cli", "platformio")),
    _doc("picocom", "Minimal serial terminal", "Opens a serial port and shows raw output; useful over SSH where a GUI terminal emulator is unavailable.", "embedded",
         flags={"-b <baud>": "baudrate", "-f": "no flow control", "--imap lfcrlf": "line ending conversion",
                "-d <dev>": "device"},
         examples=("picocom -b 115200 -f /dev/ttyUSB0",),
         see_also=("platformio", "arduino-cli")),
    # ---------------------------------------------------------------- docker
    _doc("docker", "Build, run and ship containers", "Runs a program in a container: the app plus its dependencies, isolated from the host, sharing only the kernel.", "docker",
         flags={"build -t <tag> .": "build an image from a Dockerfile",
                "run <image>": "run a container", "-it": "interactive with a TTY",
                "-v <host>:<ctr>": "mount a volume", "-p <host>:<ctr>": "publish a port",
                "--rm": "delete the container on exit", "-d": "run detached",
                "ps": "running containers", "images": "local images", "exec -it <c> sh": "shell inside a container",
                "logs -f <c>": "follow logs", "stop <c>": "stop a container", "compose up": "start a compose stack",
                "system prune": "delete unused images/containers/volumes"},
         risks=("`docker system prune -a --volumes` deletes stopped containers, all unused images and volumes - data in a volume is not recoverable.",),
         examples=("docker build -t app .", "docker run -it --rm app bash"),
         see_also=("docker compose", "podman")),
    _doc("docker compose", "Run a multi-container stack", "Reads compose.yaml and starts every service in order with a shared network and volumes.", "docker",
         flags={"up -d": "start detached", "down": "stop and remove the stack",
                "logs -f <svc>": "follow one service's logs", "build": "rebuild images",
                "exec <svc> sh": "shell in a running service", "ps": "service status"},
         examples=("docker compose up -d --build",),
         see_also=("docker",)),
    # --------------------------------------------------------------- shells
    _doc("bash", "The GNU Bourne-again shell", "The default POSIX-ish shell on most Linux systems. Non-interactive invocations read `$BASH_ENV` but not ~/.bashrc.", "bash",
         flags={"-c <cmd>": "run a command and exit", "-l": "login shell (reads profile files)",
                "-i": "interactive", "-x": "echo each command before running it (debugging)",
                "-e": "exit on the first failing command", "-u": "error on undefined variables",
                "--norc": "skip ~/.bashrc"},
         examples=("bash -x script.sh", "bash -c 'echo $HOME'"),
         see_also=("sh", "zsh", "fish")),
    _doc("zsh", "Z shell", "Powerful shell with programmable completion; the login shell on macOS.", "zsh",
         flags={"-c <cmd>": "run and exit", "-l": "login shell", "-i": "interactive", "-x": "trace commands"},
         see_also=("bash", "fish")),
    _doc("fish", "Friendly interactive shell", "Syntax highlighting and sane defaults out of the box; POSIX-ish but not POSIX-exact.", "fish",
         flags={"-c <cmd>": "run and exit", "-i": "interactive", "-l": "login shell"},
         see_also=("bash", "zsh")),
    _doc("wsl", "Windows Subsystem for Linux launcher", "Runs a Linux command inside a WSL distribution.", "wsl",
         flags={"--list --verbose": "installed distributions", "--install": "install WSL",
                "-d <distro>": "choose the distribution", "-u <user>": "run as another user",
                "-- <cmd>": "run one command"},
         examples=("wsl --list --verbose", "wsl -d Ubuntu -- ls /mnt/c"),
         see_also=("bash",)),
    _doc("cmd", "Windows Command Prompt", "The legacy Windows shell. Its batch language is limited: no pipes-within-pipes, and quoting rules differ from POSIX.", "cmd",
         flags={"/c <cmd>": "run and exit", "/k <cmd>": "run and keep the shell open", "/q": "quiet",
                "/d": "disable AutoRun commands"},
         examples=("cmd /c dir",),
         see_also=("powershell",)),
    _doc("del", "Delete files (Windows)", "Removes files with no recycle bin and no undo. On the command line this is `del`; in a batch file it is `erase`.", "powershell",
         flags={"/f": "force: delete read-only files too", "/s": "recursively delete every file in matching directories",
                "/q": "quiet: no per-file confirmation", "/p": "prompt before deleting each file"},
         risks=("!`del /f /s /q <path>` force-deletes a whole tree with no prompt and no recycle bin. A wrong drive letter wipes a disk.",),
         notes=("`del` only removes files. For directories use `rmdir /s /q` or `Remove-Item -Recurse -Force` in PowerShell.",),
         examples=("del /q *.tmp",),
         see_also=("rmdir", "rm", "powershell")),
    _doc("rmdir", "Remove directories (Windows)", "Windows `rmdir`; `/s` makes it delete the whole tree. POSIX `rmdir` only removes empty directories.", "powershell",
         flags={"/s": "remove the directory and all its subdirectories", "/q": "quiet, no confirmation"},
         risks=("`rmdir /s /q` deletes an entire subtree without asking. Verify the path first.",),
         see_also=("del", "rm", "mkdir")),
    _doc("dir", "List a directory (Windows)", "The Windows equivalent of `ls`. Also prints free space on the volume.", "powershell",
         flags={"/a": "include hidden and system files", "/w": "wide, multi-column output",
                "/s": "recurse into subdirectories", "/b": "bare: names only, no header"},
         examples=("dir /a /b",),
         see_also=("ls", "tree", "powershell")),
    _doc("copy", "Copy files (Windows)", "Copies one or more files to a destination.", "powershell",
         flags={"/y": "overwrite without prompting", "/b": "binary mode", "/v": "verify the copy"},
         examples=("copy /y build\\app.exe C:\\tools\\",),
         see_also=("cp", "xcopy", "robocopy")),
    _doc("xcopy", "Copy directories (Windows)", "Copies a whole tree; keeps going past read-only files when asked.", "powershell",
         flags={"/s": "recurse into subdirectories", "/e": "include empty directories",
                "/i": "assume the destination is a directory", "/y": "overwrite without prompting", "/h": "copy hidden files"},
         see_also=("copy", "robocopy", "cp")),
    _doc("robocopy", "Robust directory copy", "The Windows replacement for xcopy: resumable, parallel, with a summary.", "powershell",
         flags={"<src> <dst>": "source and destination", "/E": "copy subdirectories including empty ones",
                "/MIR": "mirror: make the destination identical (deletes extras)",
                "/R:<n>": "retry count", "/W:<n>": "wait between retries", "/NFL": "no file list"},
         risks=("/MIR deletes files in the destination that are absent from the source. Mirror carefully.",),
         see_also=("xcopy", "copy", "rsync")),
    _doc("move", "Move or rename (Windows)", "Rename is `move old new`.", "powershell",
         flags={"/y": "overwrite without prompting"},
         examples=("move draft.txt final.txt",),
         see_also=("mv", "ren", "powershell")),
    _doc("ren", "Rename a file (Windows)", "Renames within the current directory.", "powershell",
         flags={"<old> <new>": "source and target names"},
         see_also=("move", "mv")),
    _doc("type", "Print a file (Windows)", "The Windows `cat`.", "powershell",
         flags={},
         examples=("type CMakeLists.txt",),
         see_also=("cat", "more", "powershell")),
    _doc("cls", "Clear the screen (Windows)", "Clears the console; the positional argument selects a font preset.", "powershell",
         flags={},
         see_also=("clear", "cmd")),
    _doc("taskkill", "Terminate a process (Windows)", "Kills a process by name or PID.", "powershell",
         flags={"/f": "force terminate without asking", "/t": "also kill the child processes",
                "/pid <id>": "target by process id", "/im <name>": "target by image name"},
         risks=("/F cannot be intercepted, so the process gets no chance to flush files or shut down cleanly.",),
         examples=("taskkill /f /t /im python.exe",),
         see_also=("tasklist", "kill", "Stop-Process")),
    _doc("tasklist", "List running processes (Windows)", "Shows the processes, PIDs and session.", "powershell",
         flags={"/fi <filter>": "filter, e.g. \"imagename eq python.exe\"", "/fi \"memusage gt 100m\"": "memory filter"},
         examples=("tasklist /fi \"imagename eq python.exe\"",),
         see_also=("taskkill", "ps", "Get-Process")),
    _doc("ipconfig", "Show the network configuration (Windows)", "Addresses, gateways and DNS for every adapter.", "powershell",
         flags={"/all": "full detail including DNS and DHCP", "/release": "drop the DHCP lease",
                "/renew": "renew the DHCP lease", "/flushdns": "clear the DNS resolver cache"},
         examples=("ipconfig /all", "ipconfig /flushdns"),
         see_also=("ip addr", "nslookup", "Get-NetIPAddress")),
    _doc("where", "Locate a file or executable (Windows)", "Windows search along PATH, for both files and programs.", "powershell",
         flags={"/r <dir>": "search recursively from a directory", "/q": "show only paths"},
         examples=("where python",),
         see_also=("which", "where.exe /r . *.py", "Get-Command")),
    _doc("attrib", "Change file attributes (Windows)", "Toggles hidden, system, read-only and archive attributes.", "powershell",
         flags={"+h": "set hidden", "-h": "clear hidden", "+r": "set read-only", "-r": "clear read-only",
                "*.<ext>": "operate on a whole file class"},
         see_also=("chmod", "ls")),
    _doc("set", "Set or list environment variables (Windows cmd)", "Lists every variable when run bare; sets one with `set VAR=value`.", "powershell",
         flags={"<VAR>=<value>": "define a variable for this cmd session", "<VAR>": "print one variable's value"},
         examples=("set PATH",),
         see_also=("setx", "env", "export")),
    _doc("setx", "Persist an environment variable (Windows)", "Writes to the user environment permanently - but only affects *new* processes.", "powershell",
         flags={"<VAR> <value>": "name and value"},
         notes=("`setx` changes the registry, not the current shell; restart the terminal for it to take effect.",),
         see_also=("set", "env")),
    _doc("systeminfo", "Show Windows system information (Windows)", "OS build, boot time, memory, hotfixes.", "powershell",
         flags={"/fo list": "format the output as a list"},
         see_also=("ver", "msinfo32", "systeminfo")),
    _doc("ver", "Print the Windows version (Windows)", "One line: the product name and build number.", "powershell",
         flags={},
         see_also=("systeminfo", "pwsh -v")),
    _doc("echo", "Print arguments", "Writes its arguments to stdout. In cmd, `echo` needs `echo. text` for a leading dot.", "shell",
         flags={"-n": "omit the trailing newline (bash)", "-e": "interpret backslash escapes (bash)",
                "-E": "do not interpret escapes (bash default)", "> <file>": "redirect to a file (both shells)"},
         examples=("echo $PATH", 'echo "value=%PATH%"'),
         see_also=("printf", "pwd", "ls", "Write-Output")),
    _doc("Write-Output", "PowerShell `echo`", "Writes objects or strings to the pipeline; `echo` is an alias for it.", "powershell",
         flags={},
         see_also=("echo", "Select-Object", "Where-Object")),
    _doc("Get-Content", "Read a file (PowerShell)", "The PowerShell `cat`. `-Raw` returns one string instead of a line array.", "powershell",
         flags={"-Raw": "return the whole file as a single string", "-Tail <n>": "last n lines",
                "-Head <n>": "first n lines", "-Wait": "keep reading as the file grows", "-TotalCount <n>": "first n lines"},
         examples=("Get-Content -Tail 50 log.txt -Wait",),
         see_also=("cat", "tail", "Select-String")),
    _doc("Select-String", "Search text (PowerShell `grep`)", "Grep with a regex engine that works on the pipeline, including file objects.", "powershell",
         flags={"-Pattern <p>": "the regex to find", "-Path <file>": "search these files",
                "-CaseSensitive": "match case", "-Context <n>": "n lines of context", "-Quiet": "just the exit code"},
         examples=("Select-String -Path *.py -Pattern 'def main'",),
         see_also=("grep", "Get-Content", "findstr")),
    _doc("Select-Object", "Project fields (PowerShell)", "Chooses properties from pipeline objects; the head of every PowerShell pipeline.", "powershell",
         flags={"-First <n>": "first n objects", "-Last <n>": "last n objects",
                "-Property <names>": "which properties to keep", "-ExpandProperty <name>": "emit one property's values"},
         examples=("Get-Process | Sort-Object CPU | Select-Object -First 5 Name, CPU",),
         see_also=("Where-Object", "Sort-Object", "head")),
    _doc("Where-Object", "Filter pipeline objects (PowerShell)", "The `grep` of object pipelines; aliased to `?`.", "powershell",
         flags={"-Property <p>": "the property to test", "-GT <n>": "greater than", "-Like <pat>": "wildcard match",
                "-EQ <n>": "equal to"},
         examples=("Get-Process | Where-Object CPU -gt 100",),
         see_also=("Select-Object", "grep", "ForEach-Object")),
    _doc("Sort-Object", "Sort pipeline objects (PowerShell)", "Orders objects by a property, ascending unless `-Descending`.", "powershell",
         flags={"-Property <p>": "sort key", "-Descending": "reverse order", "-Unique": "remove duplicates"},
         examples=("Get-ChildItem | Sort-Object Length -Descending | Select-Object -First 5",),
         see_also=("sort", "Select-Object", "ls")),
    _doc("Measure-Object", "Measure pipeline objects (PowerShell)", "Count, sum, average - the PowerShell `wc`/`awk` aggregate.", "powershell",
         flags={"-Line": "count lines", "-Word": "count words", "-Character": "count characters",
                "-Sum": "sum the numeric property", "-Average": "average"},
         examples=("Get-Content file.txt | Measure-Object -Line",),
         see_also=("wc", "awk")),
    _doc("Get-ChildItem", "List files (PowerShell `ls`)", "Aliases: `ls`, `dir`, `gci`.", "powershell",
         flags={"-Recurse": "walk subdirectories", "-Filter <pat>": "wildcard filter",
                "-Include <pat>": "include pattern (needs -Recurse)", "-Name": "names only",
                "-Force": "include hidden items", "-File|-Directory": "restrict the kind"},
         examples=("Get-ChildItem -Recurse -Filter *.py",),
         see_also=("ls", "find", "Select-String")),
    _doc("Set-Location", "Change directory (PowerShell)", "Aliases: `cd`, `chdir`, `sl`.", "powershell",
         flags={"<path>": "target directory", "-": "previous directory", "~": "home directory"},
         see_also=("cd", "Get-Location")),
    _doc("Get-Location", "Print the working directory (PowerShell `pwd`)", "Aliases: `pwd`, `gl`.", "powershell",
         flags={},
         see_also=("pwd", "cd")),
    _doc("Get-Process", "List processes (PowerShell)", "Aliases: `ps`, `gps`. `-Name python*` filters.", "powershell",
         flags={"-Name <pat>": "filter by name", "-Id <pid>": "one process by id",
                "-FileVersionInfo": "include executable version details"},
         examples=("Get-Process python*",),
         see_also=("ps", "Stop-Process", "tasklist")),
    _doc("Stop-Process", "Terminate a process (PowerShell)", "Aliases: `kill`. `-Force` sends an unblockable stop.", "powershell",
         flags={"-Id <pid>": "process id", "-Name <pat>": "kill by name", "-Force": "do not ask the process to close",
                "-WhatIf": "show what would happen without doing it"},
         risks=("-Force skips cleanup handlers, so buffered output and unsaved work are lost.",),
         examples=("Stop-Process -Name python -WhatIf",),
         see_also=("kill", "taskkill", "Get-Process")),
    _doc("Invoke-WebRequest", "HTTP request (PowerShell `curl`)", "Aliases: `iwr`, `curl` in PS7. Returns a parsed response object.", "powershell",
         flags={"-Uri <url>": "the address", "-Method <m>": "GET, POST, PUT, DELETE",
                "-InFile <f>": "upload a file", "-OutFile <f>": "download to a file",
                "-UseBasicParsing": "skip the IE engine on Windows PowerShell", "-TimeoutSec <n>": "timeout"},
         examples=("Invoke-WebRequest -Uri https://api.example.com/health -UseBasicParsing",),
         see_also=("curl", "wget", "Test-NetConnection")),
    _doc("Test-Path", "Check that a path exists (PowerShell)", "Returns a boolean; the PowerShell `test -e`.", "powershell",
         flags={"-Path <p>": "the path to test", "-PathType <t>": "Leaf, Container or Any"},
         examples=("Test-Path ./build",),
         see_also=("ls", "test", "Get-ChildItem")),
    _doc("powershell", "Windows PowerShell / PowerShell 7", "Object-oriented Windows shell. Pipelines pass .NET objects, not text, so `Select-Object` and `Where-Object` work structurally.", "powershell",
         flags={"-Command <cmd>": "run and exit", "-NoProfile": "skip the profile script",
                "-NoLogo": "skip the banner", "-NonInteractive": "never prompt",
                "-ExecutionPolicy <p>": "script execution policy", "-File <script>": "run a script file"},
         notes=("Aliases worth knowing: `ls`/`dir`, `cat`/`Get-Content`, `rm`/`Remove-Item`, `?`/`Where-Object`, `%`/`ForEach-Object`.",),
         examples=("powershell -NoProfile -Command \"Get-Process | Sort-Object CPU\"",),
         see_also=("cmd", "pwsh")),
    _doc("pwsh", "PowerShell 7+ (cross-platform)", "The open-source successor to Windows PowerShell; also runs on Linux and macOS.", "powershell",
         see_also=("powershell",)),
    _doc("printf", "Formatted output", "`printf \"%s\\n\" \"$x\"` is the portable way to print, and unlike echo it never expands backslashes.", "shell",
         flags={"%s": "string", "%d": "integer", "%f": "float", "-v": "assign to a shell variable"},
         examples=('printf "%s\\n" "$USER"',),
         see_also=("echo",)),
    _doc("pwd", "Print the working directory", "Writes the absolute path of the current directory. `cd -` returns to the previous one.", "shell",
         flags={"-P": "resolve symbolic links"},
         examples=("pwd",),
         see_also=("cd", "ls")),
    _doc("cd", "Change the working directory", "A shell builtin, not a program: its effect lives in the shell, not on disk. `-` goes back to the previous directory, `~` is your home.", "shell",
         flags={"<dir>": "target directory", "-": "previous directory", "~": "home directory",
                "..": "parent directory"},
         notes=("In a shell that is re-created for every command (as in ECC's terminal) the directory must be tracked by the shell wrapper; `cd` is intercepted rather than spawned.",),
         examples=("cd ../..", "cd -"),
         see_also=("pwd", "pushd", "popd")),
    _doc("ls", "List directory contents", "One entry per line or per column; `-l` gives mode, owner, size, mtime.", "shell",
         flags={"-l": "long format", "-a": "include dotfiles", "-1": "one entry per line",
                "-h": "human readable sizes", "-t": "sort by mtime", "-R": "recurse",
                "--color=auto": "colourise when writing to a terminal"},
         examples=("ls -lah --color=auto",),
         see_also=("find", "tree", "pwd")),
    _doc("cat", "Concatenate files to stdout", "Dumps whole files; useful in a pipeline or for a quick look at a text file.", "shell",
         flags={"-n": "number lines", "-b": "number non-blank lines only", "-A": "show line ends ($- and tabs)"},
         examples=("cat -n config.json",),
         see_also=("head", "tail", "less")),
    _doc("head", "First lines of a file", "`head -n 20` avoids dumping a huge log into the terminal.", "shell",
         flags={"-n <k>": "number of lines", "-c <k>": "number of bytes"},
         examples=("head -n 20 build.log",),
         see_also=("tail", "cat", "less")),
    _doc("tail", "Last lines of a file, and follow it", "`tail -f` keeps printing as the file grows - the standard way to watch a log.", "shell",
         flags={"-n <k>": "number of lines", "-f": "follow appended output", "-F": "follow, retrying after rotation",
                "-c <k>": "number of bytes"},
         examples=("tail -f /var/log/syslog",),
         see_also=("head", "less", "journalctl")),
    _doc("grep", "Search for a pattern", "Prints lines matching a regular expression. The most-used pipeline stage in any shell.", "shell",
         flags={"-i": "case-insensitive", "-v": "invert the match", "-n": "show line numbers",
                "-r": "recurse into directories", "-E": "extended regex", "-w": "whole words only",
                "-c": "count matching lines", "-l": "list files that match", "--color=auto": "colourise matches"},
         examples=("grep -rn \"TODO\" src/", "dmesg | grep -i usb"),
         see_also=("rg", "find", "awk", "sed")),
    _doc("rg", "ripgrep - recursive, fast grep", "Respects .gitignore by default and is orders of magnitude faster than `grep -r` on a real tree.", "shell",
         flags={"-i": "case-insensitive", "-n": "line numbers", "-w": "word match",
                "--files": "list matching files only", "-g <glob>": "restrict to a file type",
                "--no-ignore": "search ignored files too", "-t <type>": "search a language type"},
         examples=("rg -n \"uint32_t\" -t cpp",),
         see_also=("grep", "find")),
    _doc("find", "Find files by predicate", "Walks the tree and applies predicates. The expression needs brackets: `-name '*.c'`.", "shell",
         flags={"<path>": "start directory", "-name <p>": "filename glob", "-type f|d": "file or directory",
                "-iname <p>": "case-insensitive name", "-mtime -1": "modified in the last day",
                "-size +1M": "larger than 1 MB", "-exec <cmd> {} \\;": "run a command per result",
                "-delete": "delete the matching files"},
         risks=("`find ... -delete` and `-exec rm` remove files with no confirmation - dry-run with `-print` first.",),
         examples=("find . -name '*.o' -print",),
         see_also=("grep", "rg", "ls")),
    _doc("sed", "Stream editor", "Substitutes text in a pipeline or edits a file in place with `-i`.", "shell",
         flags={"s/a/b/": "substitute a with b", "-i": "edit the file in place",
                "-n": "suppress automatic printing", "-E": "extended regex",
                "s/a/b/g": "global (all occurrences per line)"},
         risks=("`sed -i` rewrites the file with no backup; keep the original in git.",),
         examples=("sed 's/foo/bar/g' input.txt",),
         see_also=("awk", "grep", "tr")),
    _doc("awk", "Pattern scanning and processing", "Reads input line by line and runs a program per line; the classic text-processing tool.", "shell",
         flags={"-F <sep>": "field separator", "{print $1}": "print field 1",
                "'{sum += $1} END {print sum}'": "accumulate then print"},
         examples=("awk -F, '{sum += $2} END {print sum}' data.csv",),
         see_also=("sed", "grep", "sort")),
    _doc("wc", "Count lines, words and bytes", "The first number in `wc -l` output is always the line count.", "shell",
         flags={"-l": "lines", "-w": "words", "-c": "bytes", "-m": "characters"},
         examples=("wc -l main.c",),
         see_also=("grep", "head")),
    _doc("chmod", "Change file permissions", "Mode is three digits: owner/group/other, each a sum of 4 (read), 2 (write), 1 (execute).", "shell",
         flags={"+x": "add execute", "-x": "remove execute", "644": "rw-r--r--", "755": "rwxr-xr-x",
                "-R": "recurse into directories", "u+x": "only for the owner"},
         notes=("644 for regular files and 755 for executables is the usual default for a project.",),
         examples=("chmod +x run.sh",),
         see_also=("chown", "ls")),
    _doc("chown", "Change file owner and group", "Only root can change ownership to another user.", "shell",
         flags={"<user>:<group>": "new owner", "-R": "recurse"},
         examples=("sudo chown -R $USER .",),
         see_also=("chmod",)),
    _doc("kill", "Send a signal to a process", "Without a signal, sends SIGTERM (polite stop). `-9` is SIGKILL and cannot be handled or cleaned up.", "shell",
         flags={"-9": "SIGKILL, immediate and unclean", "-15": "SIGTERM (default)", "<pid>": "process id",
                "-l": "list signal names"},
         notes=("Use `kill` first; `-9` skips flush handlers and destructors, so buffered output can be lost.",),
         examples=("kill -TERM 4321",),
         see_also=("pkill", "ps", "killall")),
    _doc("ps", "List processes", "A snapshot of running processes.", "shell",
         flags={"aux": "all processes, users and CPU", "-ef": "all processes with full args",
                "--forest": "show the process tree", "-p <pid>": "one process"},
         examples=("ps aux --sort=-%cpu",),
         see_also=("top", "kill", "htop")),
    _doc("top", "Live process view", "Refreshes continuously; press `q` to quit, `P` to sort by CPU.", "shell",
         flags={"-p <pid>": "watch one process", "-d <s>": "refresh interval in seconds",
                "-b": "batch mode, print once"},
         see_also=("htop", "ps", "kill")),
    _doc("env", "Show or set environment variables", "With no arguments prints every variable and its value.", "shell",
         flags={"<VAR>=<val> <cmd>": "run <cmd> with one extra variable"},
         examples=("env | grep -i python",),
         see_also=("export", "printenv", "set")),
    _doc("export", "Set an environment variable in the shell", "Marks a shell variable for export to child processes.", "shell",
         flags={"<VAR>=<val>": "set and export", "-p": "list exported variables"},
         examples=("export PATH=$PATH:$HOME/bin",),
         see_also=("env", "printenv")),
    _doc("true", "Do nothing, successfully", "Exit status 0. Useful as a no-op stage in a pipeline.", "shell",
         see_also=("false",)),
    _doc("false", "Do nothing, unsuccessfully", "Exit status 1; aborts a `&&` chain.", "shell",
         see_also=("true",)),
    _doc("timeout", "Run a command with a time limit", "Wraps a command and kills it if it overruns; exit status 124 means it timed out.", "shell",
         flags={"<duration>": "e.g. 30 or 2m", "-k <grace>": "kill time after SIGTERM",
                "--preserve-status": "return the child's status, not 124"},
         examples=("timeout 10 curl -I https://example.com",),
         see_also=("watch", "sleep")),
    _doc("sleep", "Wait for a duration", "Just waits; the standard pacing tool in scripts.", "shell",
         flags={"<n>": "seconds (accepts 2m, 1h)", "-v": "verbose"},
         examples=("sleep 5",),
         see_also=("timeout", "watch")),
    _doc("tee", "Copy stdin to a file and stdout", "Lets a pipeline both display and save its output without re-running the command.", "shell",
         flags={"-a <file>": "append instead of truncating", "-i": "ignore SIGINT"},
         examples=("make 2>&1 | tee build.log",),
         see_also=("cat", "less")),
    _doc("diff", "Compare two files line by line", "Prints a unified diff of two files or directories.", "shell",
         flags={"-u": "unified format", "-r": "recursive over directories", "-q": "report only which files differ",
                "-w": "ignore whitespace"},
         examples=("diff -u old.c new.c",),
         see_also=("git diff", "cmp")),
    _doc("git commit --amend", "Replace the last commit", "Rewrites the most recent commit with the current index; the old commit becomes unreachable (but still in the reflog).", "git",
         flags={"--no-edit": "keep the existing message", "-m <msg>": "new message"},
         risks=("Amending an already-pushed commit requires a force push, which rewrites history others may have pulled.",),
         see_also=("git commit", "git reset", "git reflog")),
    # ---------------------------------------------------------------- net
    _doc("curl", "Transfer data over HTTP(S)", "The most common way to check an API from a terminal.", "net",
         flags={"-X <method>": "HTTP method", "-H '<k>: <v>'": "add a header", "-d '<data>'": "request body (implies POST)",
                "-S": "show errors even when -s is set", "-L": "follow redirects",
                "--json '<data>'": "body plus content-type headers", "-O": "save using the remote filename",
                "-o <file>": "save to a file", "-I": "HEAD request, headers only",
                "-s": "silent", "-k": "skip TLS verification (insecure)", "--fail": "non-zero exit on HTTP error",
                "-u <user:pw>": "basic auth", "-m <s>": "timeout", "-v": "verbose"},
         risks=("`-k` disables certificate verification, so the connection can be intercepted. Avoid it outside debugging.",),
         examples=("curl -sS --fail https://api.example.com/health",),
         see_also=("wget", "ssh", "nc")),
    _doc("wget", "Download files", "Non-interactive downloader.", "net",
         flags={"-O <file>": "save to a specific name", "-c": "resume a partial download",
                "-q": "quiet", "-r <n>": "recursive depth", "--no-check-certificate": "skip TLS checks"},
         examples=("wget -c https://example.com/file.iso",),
         see_also=("curl",)),
    _doc("ssh", "Secure remote shell", "Connects to a host, runs a command, or opens a tunnel. Uses public-key auth when a key is configured.", "net",
         flags={"<user>@<host>": "destination", "-p <port>": "port (usually 22)",
                "-i <key>": "identity (private key) file", "-L <l>:h:<r>": "local port forward",
                "-R <l>:h:<r>": "remote port forward", "-N": "no command, just forward ports",
                "-v": "verbose", "-o <opts>": "ssh options file"},
         notes=("`~/.ssh/config` can hold a Host block with the user, port and key for a short alias.",),
         examples=("ssh -i ~/.ssh/id_ed25519 user@host", "ssh -N -L 8080:localhost:80 user@host"),
         see_also=("scp", "ssh-keygen", "curl")),
    _doc("scp", "Copy files over SSH", "Copy over an encrypted connection using the same keys as ssh.", "net",
         flags={"-r": "recurse into directories", "-P <port>": "port (note: uppercase, unlike ssh)",
                "-p": "preserve timestamps and mode", "-C": "compress in transit"},
         examples=("scp -r firmware.bin user@host:/tmp/",),
         see_also=("ssh", "rsync", "sftp")),
    _doc("ssh-keygen", "Generate SSH key pairs", "Creates an ed25519 or RSA key pair for authenticating to servers.", "net",
         flags={"-t <type>": "ed25519 (recommended) or rsa", "-C <comment>": "label stored in the key",
                "-f <file>": "output path", "-N ''": "empty passphrase (non-interactive)"},
         examples=("ssh-keygen -t ed25519 -C \"laptop\"",),
         see_also=("ssh", "ssh-copy-id")),
    _doc("ping", "Test reachability", "Sends ICMP echo requests and reports round-trip times.", "net",
         flags={"-c <n>": "number of packets", "-W <s>": "timeout in seconds", "-n": "no reverse DNS"},
         examples=("ping -c 4 8.8.8.8",),
         see_also=("traceroute", "nslookup", "curl")),
    _doc("nc", "netcat - read and write over a socket", "Either opens a listener or connects to one; a debugging classic for raw TCP.", "net",
         flags={"-l": "listen", "-p <port>": "port", "-v": "verbose",
                "-e <prog>": "program to run on connect (check your policy)"},
         see_also=("curl", "ssh", "telnet")),
    _doc("ifconfig", "Show or configure network interfaces", "Legacy interface listing; replaced by `ip` on Linux.", "net",
         flags={"<iface>": "interface", "up|down": "bring it up or down",
                "<addr>/<netmask>": "assign an address"},
         see_also=("ip addr", "ip route")),
    _doc("ip", "Modern network configuration", "Addresses, routes, links - the iproute2 successor to ifconfig/route.", "net",
         flags={"addr show": "list addresses", "route": "show the routing table",
                "link set <iface> up": "bring an interface up", "a": "address shorthand"},
         examples=("ip addr show", "ip route"),
         see_also=("ifconfig", "ping")),
    _doc("traceroute", "Trace the network path to a host", "Shows each hop and its latency; useful when something is slow.", "net",
         flags={"-n": "no reverse DNS", "-w <s>": "wait time per probe"},
         examples=("traceroute -n example.com",),
         see_also=("ping",)),
    # ------------------------------------------------------- files and disks
    _doc("df", "Report free disk space", "One line per mounted filesystem.", "files",
         flags={"-h": "human readable", "-i": "inode usage instead of blocks", "-T": "print the filesystem type"},
         examples=("df -h",),
         see_also=("du", "mount")),
    _doc("du", "Report disk usage of files", "Summarises how much space a directory tree uses.", "files",
         flags={"-h": "human readable", "-s": "summarise (total only)", "-a": "include files",
                "-d <n>": "limit to n levels deep"},
         examples=("du -sh build/",),
         see_also=("df", "find", "ls")),
    _doc("tar", "Archive files", "Packs and unpacks tarballs. Modern tar auto-detects compression, so `-z`/`-j`/`-J` are optional.", "files",
         flags={"-c": "create", "-x": "extract", "-t": "list", "-v": "verbose",
                "-f <file>": "archive file", "-C <dir>": "change directory first",
                "-z|-j|-J": "gzip/bzip2/xz (auto-detected when reading)"},
         examples=("tar -czf release.tar.gz dist/", "tar -xf release.tar.gz -C /opt"),
         see_also=("zip", "gzip", "dd")),
    _doc("unzip", "Extract a zip archive", "The counterpart of `zip` for Windows-produced archives.", "files",
         flags={"-l": "list contents", "-d <dir>": "extract into a directory", "-o": "overwrite without asking"},
         examples=("unzip -l build.zip",),
         see_also=("tar",)),
    _doc("dd", "Copy blocks of data", "Raw block-level copy. Used for writing images to SD cards and for forensics.", "files",
         flags={"if=<file>": "input file", "of=<file>": "output file/device",
                "bs=<n>": "block size", "count=<n>": "number of blocks", "status=progress": "progress bar"},
         risks=("`dd of=/dev/sdX` with the wrong device destroys the disk and the data. Double-check the device name and size.",),
         examples=("dd if=firmware.bin of=/dev/sdX bs=1M status=progress",),
         see_also=("cp", "mkfs", "flash")),
    _doc("cp", "Copy files and directories", "Standard copy; `-r` is required for directories.", "files",
         flags={"-r": "recurse into directories", "-i": "prompt before overwriting",
                "-a": "archive mode (preserves mode, ownership, timestamps)",
                "-v": "verbose", "-u": "only copy if newer"},
         examples=("cp -a src/ build/src/",),
         see_also=("mv", "rsync", "dd")),
    _doc("mv", "Move or rename files", "Rename is `mv old new`.", "files",
         flags={"-i": "prompt before overwriting", "-v": "verbose", "-n": "never overwrite"},
         examples=("mv draft.md final.md",),
         see_also=("cp", "rm")),
    _doc("rm", "Remove files and directories", "Deletes immediately; there is no trash can.", "files",
         flags={"-r": "recurse into directories", "-f": "force, ignore missing files and never prompt",
                "-i": "prompt for every file", "-d": "remove empty directories"},
         risks=("`rm -rf` has no undo. `rm -rf /` or `rm -rf ~` deletes the system or your home directory; never run it with a variable you have not checked.",),
         notes=("Many shells alias `rm -i`, but a script or `sudo rm` bypasses the alias.",),
         examples=("rm -r build/",),
         see_also=("rmdir", "trash", "git clean")),
    _doc("mkdir", "Create directories", "`-p` creates parents and does not complain if the directory exists.", "files",
         flags={"-p": "create parent directories, no error if present", "-m <mode>": "permissions"},
         examples=("mkdir -p src/ecc/modules",),
         see_also=("cd", "rmdir")),
    _doc("ln", "Create links", "Hard links share the inode; symbolic links point at a path.", "files",
         flags={"-s": "symbolic link (default meaning for most users)", "-f": "overwrite an existing link",
                "-n": "when the target is a symlink to a dir, do not descend"},
         examples=("ln -s /opt/ecc /usr/local/bin/ecc",),
         see_also=("cp", "ls")),
    _doc("touch", "Create an empty file or update timestamps", "Also useful in `make`-style dependency checks.", "files",
         flags={"-a": "update access time only", "-m": "update modification time only",
                "-t <stamp>": "set an explicit timestamp", "-c": "do not create if missing"},
         examples=("touch build/.stamp",),
         see_also=("make", "stat")),
    _doc("stat", "Show file metadata", "Size, permissions, owner, timestamps and inode.", "files",
         flags={"-c <fmt>": "custom format", "-f": "filesystem status"},
         examples=("stat -c '%a %n' *.sh",),
         see_also=("ls", "file")),
    _doc("tree", "Show a directory as a tree", "Readable structure at a glance; install with your package manager if missing.", "files",
         flags={"-L <n>": "max depth", "-a": "include dotfiles", "-I <pat>": "ignore a pattern", "-d": "directories only"},
         examples=("tree -L 2 -I 'node_modules'",),
         see_also=("find", "ls")),
    # --------------------------------------------------------------- system
    _doc("sudo", "Run one command as root", "Executes a single command with root privileges using the sudoers policy; it also switches to root's HOME and PATH.", "system",
         flags={"-u <user>": "run as another user", "-i": "login shell as the target user",
                "-E": "preserve the caller's environment", "-n": "non-interactive, fail instead of prompting",
                "-H": "set HOME to the target user's home"},
         notes=("Prefer granting a specific capability in sudoers over blanket root. Nothing typed into a root shell is ever in your history.",),
         examples=("sudo systemctl restart nginx",),
         see_also=("su", "chown", "systemctl")),
    _doc("systemctl", "Control systemd services", "Start, stop and inspect services on a systemd host.", "system",
         flags={"status <unit>": "show state and recent log", "start|stop|restart <unit>": "change state",
                "enable|disable <unit>": "start at boot or not", "--now": "also start/stop immediately",
                "list-units": "list loaded units", "daemon-reload": "reload unit files after an edit"},
         examples=("systemctl status ssh", "sudo systemctl restart nginx"),
         see_also=("journalctl", "ps")),
    _doc("apt", "Debian/Ubuntu package manager", "Installs system packages and their dependencies from the distribution repositories.", "system",
         flags={"install <pkg>": "install", "remove <pkg>": "remove (config files kept)",
                "purge <pkg>": "remove including config", "update": "refresh the package lists",
                "upgrade": "upgrade all installed packages", "search <pat>": "search names and descriptions"},
         notes=("Run `apt update` before `apt install`, otherwise the package index is stale and the package may appear missing.",),
         examples=("sudo apt update && sudo apt install -y build-essential",),
         see_also=("apt-get", "yum", "dnf", "pacman")),
    _doc("apt-get", "Non-interactive apt", "The scriptable front end used by CI and Dockerfiles.", "system",
         flags={"update": "refresh lists", "install -y <pkg>": "install without prompting",
                "upgrade": "upgrade packages", "-s": "simulate"},
         examples=("apt-get install -y --no-install-recommends cmake",),
         see_also=("apt",)),
    _doc("pacman", "Arch Linux package manager", "Synchronises with the repos and installs packages.", "system",
         flags={"-Syu": "refresh, full upgrade and install (the canonical Arch incantation)",
                "-S <pkg>": "install", "-R <pkg>": "remove", "-Q <pkg>": "query",
                "-Syu --needed": "avoid reinstalling up-to-date packages"},
         examples=("sudo pacman -Syu --needed base-devel",),
         see_also=("apt", "dnf")),
    _doc("which", "Locate an executable on PATH", "Prints the path of the first match.", "system",
         flags={"-a": "list every match"},
         examples=("which -a python",),
         see_also=("where", "type", "command -v")),
    _doc("man", "Show a command's manual", "The canonical documentation. `man 5 fopen` reads section 5.", "system",
         flags={"-k <expr>": "search descriptions", "<n> <name>": "read a specific section"},
         examples=("man 3 printf",),
         see_also=("help", "apropos")),
    _doc("less", "Page through text", "The pager used by `man`. `/` searches, `n` next match, `q` quits.", "system",
         flags={"/<pat>": "search forward", "-n <n>": "first <n> lines", "-R": "interpret colours"},
         examples=("git log | less",),
         see_also=("more", "cat", "tail")),
    _doc("vim", "Modal text editor", "Two modes: normal (motion and commands) and insert (typing). `i` enters insert, `Esc` returns to normal, `:wq` writes and quits.", "system",
         flags={"-c <cmd>": "run a command on load", "-u <file>": "use a specific vimrc",
                "-p <files>": "open several tabs", "+<n>": "jump to line n"},
         notes=("`:w` write, `:q` quit, `:wq` both, `dd` delete line, `yy` yank, `p` paste, `/x` search.",),
         examples=("vim -c 'set number' main.c",),
         see_also=("nano", "emacs")),
    _doc("nano", "Simple terminal editor", "Every shortcut is shown at the bottom of the screen.", "system",
         flags={"-w": "disable line wrapping", "+<n>": "start at line n"},
         see_also=("vim",)),
    # ------------------------------------------------------------ redirection
    _doc("|", "Pipe - feed stdout of one command into stdin of the next", "Chains commands: each stage starts as soon as it has input, so streaming tools work together.", "shell",
         examples=("git log --oneline | head -20", "dmesg | grep -i usb | tail -5"),
         notes=("A pipe's exit status is that of the LAST stage; check intermediate stages with `set -o pipefail`.",),
         see_also=("&&", "grep", "tee")),
    _doc("&&", "Run the next command only if the previous succeeded", "Chains steps that must not run on failure - the classic build line.", "shell",
         examples=("make && ./run_tests", "sudo apt update && sudo apt install -y vim"),
         see_also=("||", "|", ";")),
    _doc("||", "Run the next command only if the previous failed", "A fallback or error handler.", "shell",
         examples=("command -v pwsh || echo \"pwsh not installed\""),
         see_also=("&&", "|")),
    _doc(";", "Run commands sequentially regardless of outcome", "Separator, not an operator: later commands run even if earlier ones failed.", "shell",
         see_also=("&&", "||")),
    _doc(">", "Redirect stdout to a file, truncating it", "Creates the file if needed and discards existing contents.", "shell",
         examples=("make > build.log 2>&1",),
         notes=("`2>&1` sends stderr into stdout's destination - always add it when capturing a build.",),
         see_also=(">>", "2>&1", "tee")),
    _doc(">>", "Redirect stdout to a file, appending", "Adds to the end instead of overwriting - what you want for a log.", "shell",
         examples=("echo \"$date\" >> run.log",),
         see_also=(">", "tee")),
    _doc("2>&1", "Send stderr into stdout's destination", "Combining with `>` gives one log containing both streams.", "shell",
         examples=("python main.py > out.log 2>&1",),
         see_also=(">", "tee")),
    _doc("~", "Home directory shortcut", "Expands to the user's home directory in paths.", "shell",
         examples=("cd ~/projects", "ls ~/.ssh"),
         see_also=("cd", "pwd")),
)

_BY_NAME: dict[str, CommandDoc] = {doc.name: doc for doc in _COMMANDS}

#: Case-insensitive index.  PowerShell cmdlets are CamelCase (``Get-Content``)
#: and PowerShell itself is case-insensitive, while POSIX tools are lowercase;
#: one lowercased index handles both without a second lookup path.
_BY_NAME_LOWER: dict[str, CommandDoc] = {doc.name.lower(): doc for doc in _COMMANDS}


def _flag_key(raw: str) -> str:
    """Normalise a knowledge-base flag key to its switch.

    Entries are written for humans (``-m <msg>``, ``--color=auto``, ``/p``), so
    the lookup key is the leading switch and any placeholder is dropped.
    ``<n> <name>`` and ``.: ``-style entries have no switch at all and are
    skipped by the caller's ``startswith`` test.
    """
    head = raw.split()[0] if raw.split() else raw
    return head.partition("=")[0]


def _build_flag_table(doc: CommandDoc) -> dict[str, tuple[str, bool]]:
    """``flag -> (description, takes_value)`` for one command.

    ``takes_value`` comes from the placeholder: a key like ``-m <msg>`` means
    the flag consumes the next argument, which is what stops ``git log -n 20``
    from reporting ``20`` as a positional argument.
    """
    table: dict[str, tuple[str, bool]] = {}
    for raw, description in doc.flags.items():
        parts = raw.split()
        key = _flag_key(raw)
        if not key.startswith(("-", "/")):
            continue
        table[key] = (description, len(parts) > 1)
    return table


#: Per-command flag tables, built once at import.
_FLAGS_BY_COMMAND: dict[str, dict[str, tuple[str, bool]]] = {
    doc.name: _build_flag_table(doc) for doc in _COMMANDS
}

#: Global fallback: ``flag -> (description, takes_value, owning command)``.
#: Only consulted for a command that is *not* in the knowledge base, so a known
#: command never gets another command's flag description.
_FLAG_INDEX: dict[str, tuple[str, bool, str]] = {}
for _entry in _COMMANDS:
    for _flag, (_desc, _takes) in _FLAGS_BY_COMMAND[_entry.name].items():
        _FLAG_INDEX.setdefault(_flag, (_desc, _takes, _entry.name))

CATEGORIES: tuple[str, ...] = tuple(sorted({d.category for d in _COMMANDS}))

# ------------------------------------------------------------------- risks

#: ``(predicate, message)`` pairs.  A predicate gets the raw lowercased line and
#: the list of already-seen commands; it returns True when the risk applies.
_RISK_RULES: tuple[tuple[str, str], ...] = (
    (r"\brm\s+(-[a-z]*\s+)*-[a-z]*[rR][a-z]*f|rm\s+(-[a-z]*\s+)*-[a-z]*f[a-z]*[rR]",
     "!`rm -rf` deletes recursively with no confirmation and no undo. Check the path argument."),
    (r"\brm\s+(-[a-zA-Z]+\s+)*(/|~|\$HOME|\*)\s*$",
     "!`rm -rf /` or `rm -rf ~` would delete the entire filesystem or your home directory."),
    (r"\brm\s+.*\bsudo\b",
     "Running `rm` through sudo deletes root-owned files; there is no undo."),
    (r"\bgit\s+reset\s+.*--hard",
     "!`git reset --hard` throws away every uncommitted change in the working tree and index."),
    (r"\bgit\s+push\b.*(--force\b(?!-with-lease)|(^|\s)-f(\s|$))",
     "!`git push --force` can delete commits on the remote that you have not fetched. Use `--force-with-lease`."),
    (r"\bgit\s+clean\b.*-f",
     "`git clean -f` deletes untracked files irreversibly. Run with `-n` first to preview."),
    (r"\bgit\s+clean\b.*-x",
     "`git clean -x` also removes ignored files, which usually includes your build output."),
    (r"\bgit\s+checkout\s+--\s+\.|\bgit\s+restore\s+\.\s*$",
     "Discarding all working-tree changes cannot be undone except through the reflog of a *commit*; the changes were never committed."),
    (r"\bgit\s+branch\s+.*-D",
     "`git branch -D` deletes a branch even with unmerged commits; those commits become unreachable."),
    (r"\bgit\s+reset\s+--hard\b.*HEAD",
     "Combined with HEAD this resets to the current commit, which still discards uncommitted work."),
    (r"\bgit\s+filter-branch\b|\bgit\s+filter-repo\b",
     "Rewrites history for the whole repository; every existing clone needs a fresh clone or a force push."),
    (r"\bgit\s+commit\b.*--amend",
     "Amending rewrites the last commit; if it was pushed you must force-push, which rewrites shared history."),
    (r"\bgit\s+push\b.*--delete\b|\bgit\s+push\b.*\s:",
     "Deleting a remote branch affects everyone using it."),
    (r"\bdd\b.*of=/dev/",
     "!`dd of=/dev/...` writes raw blocks to a device: the wrong device destroys the disk."),
    (r"\bmkfs(\.[a-z0-9]+)?\s+/dev/",
     "!`mkfs` erases a device immediately - any data on it is gone."),
    (r"\bformat\s+[a-zA-Z]:",
     "!`format C:` erases a whole Windows volume. Double-check the drive letter."),
    (r"\bdel\b.*/f\s*/s\s*/q\b.*[a-zA-Z]:",
     "!`del /f /s /q C:\\...` force-deletes an entire directory tree with no prompt and no recycle bin."),
    (r"\brd\b.*/s\b|\brmdir\b.*/s\b",
     "`rmdir /s` removes the directory and everything in it without confirmation."),
    (r"\bsudo\b",
     "Runs as root: no permission errors, but also no safety net. Confirm the command before pressing Enter."),
    (r"\bchmod\b.*777",
     "777 grants every permission to everyone; on a shared host that is a security problem."),
    (r"\bchown\b.*-R\s+root",
     "Recursively giving root ownership breaks tools that run as your own user."),
    (r":\(\)\s*\{.*\|.*&.*\}\s*;?\s*:",
     "!That is a fork bomb - it will exhaust the process table and the machine will need a reboot."),
    (r"\bshutdown\b|\breboot\b|\bhalt\b",
     "Shuts the machine down; any unsaved work in other applications is lost."),
    (r"\bkill\s+-9\b",
     "SIGKILL cannot be handled: the process gets no chance to flush buffers or run destructors."),
    (r"\bdrop\s+(table|database)\b|\btruncate\s+table\b",
     "!A DROP/TRUNCATE statement removes data immediately and the transaction log will not save you."),
    (r"\bcurl\b.*(-k\b|--insecure)",
     "TLS verification is disabled, so the response can be forged or tampered with."),
    (r"\bssh\b.*-o\s+StrictHostKeyChecking=no",
     "Disabling host key checking means you cannot detect a man-in-the-middle."),
    (r">\s*/dev/(sd[a-z]|nvme\d|disk\d)",
     "Redirecting output into a block device overwrites raw data on that device."),
    (r"\bhistory\b\s+-c",
     "Clearing history is irreversible and removes the only local record of the command."),
    (r"\btruncate\b.*-s\s*0\b",
     "Truncating a file to zero bytes destroys its contents immediately."),
    (r"\bnpm\s+(install|uninstall)\b.*--force|--legacy-peer-deps",
     "Bypassing the dependency resolver can install a broken dependency tree."),
    (r"\bpip\s+install\b.*--break-system-packages|--ignore-installed",
     "Installing into the system interpreter can overwrite distro-managed packages and break the OS tooling."),
    (r"\bplatformio\b.*run\b.*-t\s+erase|--target\s+erase",
     "Erasing the flash removes the program currently on the device."),
    (r"\bavrdude\b.*-U\s+flash:e:",
     "Erasing flash requires a blank chip; it cannot be undone."),
)

_COMPILED_RISKS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), message) for pattern, message in _RISK_RULES
)


def _risk_for(command: str) -> list[str]:
    """All risk notes that apply to *command* (already redacted)."""
    risks: list[str] = []
    for pattern, message in _COMPILED_RISKS:
        if pattern.search(command):
            risks.append(message)
    return risks


# ------------------------------------------------------------------ parsing

#: Operators that separate pipeline stages, longest first so ``&&`` wins over ``&``.
_STAGE_SEPARATORS = ("||", "&&", "|", ";", "&")

#: Shell operators recognised while splitting, mapped to a human description.
_OPERATORS: dict[str, str] = {
    "|": "pipe into the next command",
    "||": "run the next command only if this one fails",
    "&&": "run the next command only if this one succeeds",
    ";": "then run",
    "&": "run in the background",
    "&>": "redirect both streams",
}

#: Flags that take the next token as their value.  Only consulted for a command
#: that has no explicit flag table entry, so ``wc -l`` is never mistaken for a
#: value-taking ``-l``.
_VALUE_FLAG_HINTS = frozenset(
    {"-o", "-m", "-U", "-I", "-D", "-L", "-g", "-O", "-B", "-P", "-X", "-w", "-j", "-y", "-z"}
)


def tokenize(text: str) -> list[str]:
    """Split *text* into tokens, honouring quotes.

    Deliberately not :func:`shlex.split`: that treats a backslash as an escape,
    which turns the Windows path ``C:\\temp`` into ``C:temp``.  Quote handling is
    the only escaping that matters when reading a command for explanation, and a
    partial parse is far more useful here than an exception - unbalanced quotes
    simply leave the quote character in the token.
    """
    tokens: list[str] = []
    current: list[str] = []
    quote: str | None = None
    has_content = False
    for char in text or "":
        if quote:
            if char == quote:
                quote = None
            else:
                current.append(char)
            continue
        if char in {"'", '"'}:
            quote = char
            has_content = True
            continue
        if char.isspace():
            if current or has_content:
                tokens.append("".join(current))
                current = []
                has_content = False
            continue
        current.append(char)
    if current or has_content:
        tokens.append("".join(current))
    return tokens


def split_stages(text: str) -> list[str]:
    """Split a command line into pipeline stages on ``|``, ``&&``, ``||``, ``;``.

    Operator characters inside quotes must not split, so the scan tracks quote
    state rather than using a plain ``str.split``.
    """
    stages: list[str] = []
    current: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(text):
        char = text[index]
        if quote:
            current.append(char)
            if char == quote:
                quote = None
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            current.append(char)
            index += 1
            continue
        matched = next((op for op in _STAGE_SEPARATORS if text.startswith(op, index)), None)
        if matched:
            stages.append("".join(current).strip())
            current = []
            index += len(matched)
            continue
        current.append(char)
        index += 1
    stages.append("".join(current).strip())
    return [stage for stage in stages if stage]


def operators_in(text: str) -> list[str]:
    """Shell operators used in *text*, in order (``|``, ``&&`` ...)."""
    found: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(text):
        char = text[index]
        if quote:
            if char == quote:
                quote = None
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            index += 1
            continue
        matched = next(
            (op for op in ("&>", "||", "&&", "|", ";", "&") if text.startswith(op, index)), None
        )
        if matched:
            found.append(matched)
            index += len(matched)
            continue
        index += 1
    return found


@dataclass(frozen=True)
class _Match:
    """Which knowledge-base entry a token sequence resolved to."""

    doc: CommandDoc
    #: How many leading tokens the command name itself consumed.
    consumed: int


def _lookup(tokens: list[str]) -> _Match | None:
    """Longest-prefix match against the knowledge base (``git rebase`` > ``git``).

    Two behaviours matter for correctness:

    * The number of consumed tokens is returned, because ``rebase`` in
      ``git rebase`` is part of the command name, not a positional argument.
    * ``python -m <tool>`` is resolved against ``<tool>``'s table.  Almost every
      Python tool is invoked this way, and ``python`` alone knows nothing about
      ``pip install -r``, so without this the flags come out unrecognised.
    """
    # ``python -m pip install ...`` -> resolve against "pip install" / "pip".
    if len(tokens) >= 3 and tokens[1] == "-m" and Path(tokens[0]).name.lower().startswith("python"):
        for depth in (2, 1):
            candidate = " ".join(
                part.lower().removesuffix(".exe") for part in tokens[2 : 2 + depth]
            )
            doc = _BY_NAME_LOWER.get(candidate)
            if doc is not None:
                return _Match(doc=doc, consumed=2 + depth)
    for depth in (3, 2, 1):
        if len(tokens) < depth:
            continue
        parts: list[str] = []
        for token in tokens[:depth]:
            if token.startswith("-"):
                break
            parts.append(token.lower())
        if not parts:
            continue
        # PowerShell writes the exe as ``powershell.exe``/``cmd.exe``.
        name = " ".join(part.removesuffix(".exe") for part in parts)
        doc = _BY_NAME_LOWER.get(name)
        if doc is not None:
            return _Match(doc=doc, consumed=len(parts))
    return None


def _resolve_flag(
    doc: CommandDoc | None, name: str, whole: str
) -> tuple[str, bool, bool, str]:
    """Return ``(description, takes_value, known, source)`` for one flag token.

    Resolution order is deliberate: the command's own table wins; the global
    index is consulted **only** for a command that is not in the knowledge base,
    and the result is tagged with the command it was borrowed from.  Consulting
    the global index unconditionally produces confident nonsense such as
    ``rm -r`` being described as remote branches only.
    """
    if doc is not None:
        table = _FLAGS_BY_COMMAND.get(doc.name, {})
        entry = table.get(whole) or table.get(name)
        if entry is not None:
            return entry[0], entry[1], True, ""
    entry = _FLAG_INDEX.get(whole) or _FLAG_INDEX.get(name)
    if entry is not None:
        return entry[0], entry[1], doc is None, entry[2]
    return "", False, False, ""


def _is_flag_token(token: str, table: dict[str, tuple[str, bool]]) -> bool:
    """True when *token* looks like an option rather than a value.

    POSIX tools use ``-``; Windows built-ins (``del /f /s /q``) use ``/``.  A
    leading slash only counts as a flag when the resolved command actually uses
    slash switches, so ``/dev/null`` stays a path.
    """
    if token == "-":
        return False
    if token.startswith("--"):
        return True
    if token.startswith("-"):
        return True
    return token.startswith("/") and any(key.startswith("/") for key in table)


def _starts_with_flag(
    name: str, table: dict[str, tuple[str, bool]], doc: CommandDoc | None
) -> bool:
    """True when a longer known flag begins with *name* (``-Wall`` > ``-W``).

    Without this, ``gcc -Wall`` would be shredded into ``-W -a -l -l`` because
    each individual letter happens to be a flag somewhere in the base.
    """
    longer = f"{name}"
    keys: Iterable[str] = table if table else _FLAG_INDEX
    return any(key != longer and key.startswith(longer) for key in keys)


def _flag_entry(
    table: dict[str, tuple[str, bool]], doc: CommandDoc | None, char: str
) -> tuple[str, bool, str] | None:
    """Resolve the short flag ``-<char>`` for combined-flag expansion."""
    key = f"-{char}"
    if table:
        entry = table.get(key)
        if entry is not None:
            return entry[0], entry[1], ""
    entry = _FLAG_INDEX.get(key)
    return (entry[0], entry[1], entry[2]) if entry is not None else None



def _split_flags(
    tokens: list[str], start: int, doc: CommandDoc | None = None
) -> tuple[list[FlagDoc], list[str]]:
    """Interpret tokens from *start* as flags; returns (docs, arguments).

    Handles ``-abc`` (combined short flags), ``--flag=value``, ``--`` (end of
    options) and value-taking flags.  A value-taking flag swallows the next
    token, because the value belongs to the flag rather than to the command.
    """
    docs: list[FlagDoc] = []
    arguments: list[str] = []
    table = _FLAGS_BY_COMMAND.get(doc.name, {}) if doc is not None else {}
    index = start
    terminated = False
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if terminated:
            arguments.append(token)
            continue
        if token == "--":
            terminated = True
            continue
        if not _is_flag_token(token, table):
            arguments.append(token)
            continue

        name, _, inline = token.partition("=")
        whole = f"{name}={inline}" if inline else name
        description, takes_value, known, source = _resolve_flag(doc, name, whole)
        has_value = (
            index < len(tokens) and not tokens[index].startswith(("-", "/"))
        )
        if (
            not takes_value
            and not inline
            and doc is None
            and name in _VALUE_FLAG_HINTS
            and has_value
        ):
            # Only an unrecognised command falls back to the generic hint list;
            # a known command always says for itself which flags take a value.
            takes_value = True
        if takes_value and not inline and has_value:
            # The value belongs to the flag, not to the command: `-m "msg"` must
            # not report the message as a positional argument.
            inline = tokens[index]
            index += 1

        # ``-abc`` is three short flags - but only when every letter is itself a
        # known flag *of this command*.  Otherwise ``-O2`` and ``-sb`` would be
        # shredded into meaningless fragments.
        if (
            not known
            and len(name) > 2
            and not name.startswith("--")
            and not _starts_with_flag(name, table, doc)
        ):
            entries = [_flag_entry(table, doc, char) for char in name[1:]]
            if all(entry is not None for entry in entries):
                docs.extend(
                    FlagDoc(f"-{char}", entry[0], entry[1], doc is None or not entry[2], entry[2])
                    for char, entry in zip(name[1:], entries, strict=True)
                )
                continue

        docs.append(FlagDoc(name, description, takes_value, known, source))
    return docs, arguments



# ------------------------------------------------------------------ explain


def explain(command: str) -> Explanation:
    """Explain a command line.

    Always returns something useful.  A partially unknown line is described as
    far as it can be - known flags, pipeline shape, obvious risks - and the
    parts it could not attribute are listed rather than guessed at.
    """
    raw = (command or "").strip()
    safe = redact(raw)
    if not raw:
        return Explanation(
            command=safe,
            summary="Nothing to explain",
            purpose="The command is empty.",
            flags=[],
            risks=[],
            see_also=[],
            category="none",
            notes=["Type a command to get an explanation."],
            recognized=False,
        )

    risks = _risk_for(safe)
    stages_text = split_stages(raw)
    ops = operators_in(raw)

    flags: list[FlagDoc] = []
    arguments: list[str] = []
    stage_lines: list[str] = []
    unknown_commands: list[str] = []
    notes: list[str] = []
    categories: list[str] = []
    primary: CommandDoc | None = None
    seen: set[tuple[str, str]] = set()

    def collect(stage_flags: list[FlagDoc], stage_args: list[str]) -> None:
        for flag in stage_flags:
            key = (flag.flag, flag.description)
            if key not in seen:
                seen.add(key)
                flags.append(flag)
        arguments.extend(stage_args)

    for position, stage in enumerate(stages_text):
        tokens = tokenize(stage)
        if not tokens:
            continue
        match = _lookup(tokens)
        if match is None:
            head = tokens[0].removesuffix(".exe").lower()
            if position > 0 or not _is_shell_word(head):
                unknown_commands.append(tokens[0])
            stage_flags, stage_args = _split_flags(tokens, 1)
            if position > 0:
                stage_lines.append(f"`{tokens[0]}` {_describe_unknown(head)}")
            else:
                stage_lines.append(f"`{tokens[0]}` is not in the knowledge base")
            for flag in stage_flags:
                stage_lines.append(
                    f"`{flag.flag}` {flag.description}"
                    if flag.known
                    else f"`{flag.flag}` is not in the knowledge base"
                )
            for argument in stage_args:
                stage_lines.append(f"passes `{argument}` as an argument")
            collect(stage_flags, stage_args)
            continue

        doc = match.doc
        primary = primary or doc
        categories.append(doc.category)
        stage_flags, stage_args = _split_flags(tokens, match.consumed, doc)
        collect(stage_flags, stage_args)
        stage_lines.append(_stage_description(doc, tokens, stage_args))
        for entry in doc.risks:
            if entry not in notes:
                notes.append(entry)

    if primary is None:
        first = tokenize(stages_text[0])[0] if tokenize(stages_text[0]) else raw.split()[0]
        return Explanation(
            command=safe,
            summary=f"`{redact(first)}` is not in the knowledge base",
            purpose=(
                "ECC does not have a curated entry for this command. The flags and "
                "pipeline structure below were still parsed, and the risk rules "
                "were still applied."
            ),
            flags=flags,
            risks=risks,
            see_also=_related(first),
            category="unknown",
            stages=stage_lines,
            arguments=arguments,
            unknown=[f.flag for f in flags if not f.known],
            unknown_commands=unknown_commands or [redact(first)],
            notes=notes,
            recognized=False,
        )

    summary = _build_summary(primary, stages_text, flags)
    for extra in primary.notes:
        if extra not in notes:
            notes.append(extra)
    see_also = [item for item in primary.see_also if item != primary.name]

    return Explanation(
        command=safe,
        summary=summary,
        purpose=_build_purpose(primary, stages_text, ops, len(stage_lines)),
        flags=flags,
        risks=risks,
        see_also=see_also[:6],
        category=categories[0] if categories else "unknown",
        stages=stage_lines,
        arguments=arguments,
        unknown=[f.flag for f in flags if not f.known],
        unknown_commands=unknown_commands,
        notes=notes,
        recognized=True,
    )


def _is_shell_word(word: str) -> bool:
    return word in {"sh", "bash", "zsh", "fish", "eval", "exec", "time", "env", "sudo", "nohup"}


def _stage_description(doc: CommandDoc, tokens: list[str], arguments: list[str]) -> str:
    """One sentence describing what a single pipeline stage does."""
    lead = f"`{doc.name}` {doc.summary.lower()}"
    if doc.name in {"grep", "rg", "find"} and arguments:
        target = next((a for a in arguments if not a.startswith("-")), "")
        if target:
            lead += f" over `{target}`"
    elif doc.name.startswith("head") and any(a in tokens for a in ("-n", "-c")):
        lead += " (limited output)"
    elif doc.name == "tail" and "-f" in tokens:
        lead += " (following new output)"
    elif doc.name == "tee" and arguments:
        lead += f", writing a copy to `{arguments[0]}`"
    return lead.rstrip(".") + "."


def _build_purpose(doc: CommandDoc, stages: list[str], ops: list[str], described: int) -> str:
    base = doc.purpose
    if len(stages) > 1:
        described_ops = ops[: max(len(stages) - 1, 0)]
        joined = ", ".join(f"`{op}` ({_OPERATORS.get(op, 'separator')})" for op in described_ops)
        return (
            f"{base} This line is a {described}-stage pipeline: {joined}. "
            "Each stage starts as soon as the previous one produces output, "
            "so nothing is buffered in full."
        )
    return base


def _build_summary(doc: CommandDoc, stages: list[str], flags: list[FlagDoc]) -> str:
    if len(stages) > 1:
        return f"{doc.summary} - {len(stages)} pipeline stages"
    known = [f for f in flags if f.known]
    if known:
        return f"{doc.summary} (with {' '.join(f.flag for f in known[:4])})"
    return doc.summary


def _describe_unknown(word: str) -> str:
    return "is not in the knowledge base; run `<command> --help` for its own documentation"


def _related(word: str) -> list[str]:
    """Next things to try when a command is unknown."""
    lowered = word.removesuffix(".exe").lower()
    if lowered in _BY_NAME_LOWER:  # pragma: no cover - only called for unknowns
        return list(_BY_NAME_LOWER[lowered].see_also)
    return ["man", "--help", "ls", "cd", "pwd"]


# ------------------------------------------------------------------- search


def search(query: str, limit: int = 20) -> list[CommandDoc]:
    """Search the knowledge base by name, summary or category."""
    needle = (query or "").strip().lower()
    if not needle:
        return []
    scored: list[tuple[int, CommandDoc]] = []
    for doc in _COMMANDS:
        if needle in doc.name.lower():
            rank = 0
        elif needle in doc.summary.lower():
            rank = 1
        elif needle in doc.purpose.lower():
            rank = 2
        elif needle == doc.category.lower():
            rank = 3
        else:
            continue
        scored.append((rank, doc))
    scored.sort(key=lambda item: (item[0], item[1].name))
    return [doc for _rank, doc in scored[: max(1, limit)]]


def commands_in_category(category: str) -> list[CommandDoc]:
    return sorted(
        (d for d in _COMMANDS if d.category == category.lower()), key=lambda d: d.name
    )


def known_command(name: str) -> bool:
    """True when *name* (or ``tool subcommand``) is in the knowledge base."""
    lowered = (name or "").strip().lower().removesuffix(".exe")
    if lowered in _BY_NAME_LOWER:
        return True
    head, _, tail = lowered.partition(" ")
    return bool(tail) and f"{head} {tail.split()[0]}" in _BY_NAME_LOWER


def explain_many(commands: Iterable[str]) -> list[Explanation]:
    return [explain(command) for command in commands]


__all__ = [
    "CATEGORIES",
    "CommandDoc",
    "Explanation",
    "FlagDoc",
    "commands_in_category",
    "explain",
    "explain_many",
    "known_command",
    "operators_in",
    "search",
    "split_stages",
    "tokenize",
]