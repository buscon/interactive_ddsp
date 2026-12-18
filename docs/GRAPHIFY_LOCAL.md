# Local Graphify graphs

`graphify-out/` is a local, ignored cache, not a shared or branch-specific
artifact. `.graphifyignore` remains tracked and specifies paths to exclude from
Graphify scans; verify its behavior before scanning. Git ignore rules do not protect
already tracked files or erase history, and force-adding ignored files can still
publish them.

## Setup in each clone

From the clone's root, with Graphify installed, inspect existing hooks and
`core.hooksPath` before changing anything. Back up existing hooks and Git config;
the installer can modify hooks, Git configuration and `.gitattributes`.
Then run:

```sh
graphify hook install
graphify hook status
```

Hooks are local to the clone, not installed by a checkout or shared through Git.
The installed version tested here adds post-commit, post-checkout, post-merge
and post-rewrite hooks. Its code-only rebuild runs asynchronously, so a
successful commit or switch does not mean the graph is ready or up to date.
Inspect `~/.cache/graphify-rebuild.log` for completion and errors. The tested
post-checkout hook runs for a checkout that changes HEAD only when an output
directory already exists. Hooks may skip during Git operations, and a rebuild can fail or
refuse to shrink a graph. `GRAPHIFY_SKIP_HOOK=1` suppresses the tested hooks for
an individual Git command.

The tested Graphify hooks deliberately skip linked Git worktrees. Use a separate
clone if automatic rebuilding there is required. Switching branches in a clone
reuses the same cache: it is not an immutable graph per branch, and asynchronous
rebuilds can leave it temporarily stale. Check the log and graph before relying
on it; if isolation matters, use separate clones.

## Older branches and safety

Older commits may track graph files. Before switching, merging, rebasing or
cherry-picking between those commits and this change, stop any background
rebuild and back up the entire `graphify-out/` directory **outside the
repository**, along with any other local changes. Git may remove tracked
outputs when moving to the new commit, refuse a checkout because local files
would be overwritten, or restore old tracked outputs on an older branch. Do not
force checkout or clean ignored files to resolve this; inspect `git status` and
preserve the backup first. Older branches need this change merged or
cherry-picked before they share the new tracking policy.

Graphify exclusions are best-effort scan filters, not a privacy or security
boundary: patterns and behavior vary by version and scan root. Test exclusions
on synthetic files before use, and do not scan sensitive or held-out material
unless explicitly authorized. Graphs, caches and logs can contain source paths
or content, including material from earlier scans; protect backups and review
any artifact before sharing. Ignoring outputs does not remove previously
committed data from Git history.
