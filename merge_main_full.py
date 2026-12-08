#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated merge script to merge the 'main-full' branch (teacher version)
into the 'main' branch (student version).

This script performs:
1. Pre-flight safety checks (clean working tree, branch existence).
2. Switching to the target branch ('main').
3. Triggering the Git merge ('git merge --no-commit --no-ff main-full').
4. Automatic resolution and purging of files and directories reserved for 'main-full'
   (including associated modify/delete conflicts).
5. Explicit protection of student exceptions (e.g., doc/data-analysis/datacrunch_notebook.md).
6. Clear detection and reporting of any legitimate conflicts on student files.
7. Index audit and automatic commit (or --dry-run / --no-commit modes).

Usage:
    python merge_main_full.py
    python merge_main_full.py --dry-run
    python merge_main_full.py --no-commit
    python merge_main_full.py --source main-full --target main
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import List, Set, Tuple


# In-script exclusion configuration
EXCLUDED_DIRS: List[str] = [
    "doc/teachers",
    "doc/toy_model",
    "input/data_analysis",
    "input/runner",
    "input/toy_model_params",
    "input/toy_model_param",
    "output/runner",
    "output/data_analysis",
    "tests",
]

# Special case: partially excluded directory
PARTIALLY_EXCLUDED_DIRS = {
    "doc/data-analysis": {
        "keep": ["doc/data-analysis/datacrunch_notebook.md"]
    }
}

# Individual files to exclude
EXCLUDED_FILES: List[str] = [
    "merge_main_full.py",  # Merging script is only kept on 'main-full'
    "main_runner.py",
    "my_little_europe_data_analysis.py",
    "my_toy_ex_italy.py",
    "requirements-dev.txt",
    "README.md",  # On 'main', README_students.md is kept instead
]

# Protected files that must NEVER be deleted
PROTECTED_FILES: Set[str] = {
    "doc/data-analysis/datacrunch_notebook.md",
    "README_students.md",
    "my_toy_ex_country.py",
    "my_little_europe_lt_uc.py",
}


class Colors:
    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"


def log_info(msg: str):
    print(f"{Colors.OKCYAN}ℹ {msg}{Colors.ENDC}")


def log_success(msg: str):
    print(f"{Colors.OKGREEN}✔ {msg}{Colors.ENDC}")


def log_warn(msg: str):
    print(f"{Colors.WARNING}⚠ {msg}{Colors.ENDC}")


def log_error(msg: str):
    print(f"{Colors.FAIL}✖ {msg}{Colors.ENDC}", file=sys.stderr)


def log_header(msg: str):
    print(f"\n{Colors.BOLD}{Colors.HEADER}=== {msg} ==={Colors.ENDC}")


def run_cmd(args: List[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    """Execute a subprocess command and return CompletedProcess."""
    return subprocess.run(
        args,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def get_git_root() -> Path:
    """Check and return the Git repository root directory."""
    try:
        proc = run_cmd(["git", "rev-parse", "--show-toplevel"], cwd=Path.cwd())
        return Path(proc.stdout.strip())
    except subprocess.CalledProcessError:
        log_error("Error: This script must be run inside a valid Git repository.")
        sys.exit(1)


def get_current_branch(root: Path) -> str:
    """Return the name of the current Git branch."""
    proc = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
    return proc.stdout.strip()


def is_working_tree_clean(root: Path) -> bool:
    """Check if the working tree has no uncommitted changes on tracked files."""
    # Check staged and unstaged diff on tracked files
    res1 = run_cmd(["git", "diff", "--quiet"], cwd=root, check=False)
    res2 = run_cmd(["git", "diff", "--cached", "--quiet"], cwd=root, check=False)
    return (res1.returncode == 0) and (res2.returncode == 0)


def get_unmerged_files(root: Path) -> List[Tuple[str, str]]:
    """Return the list of conflicted files (status_code, filepath)."""
    proc = run_cmd(["git", "status", "--porcelain"], cwd=root, check=False)
    unmerged = []
    conflict_codes = {"UU", "AA", "UD", "DU", "DD", "AU", "UA"}
    for line in proc.stdout.splitlines():
        if len(line) >= 4:
            code = line[:2]
            filepath = line[3:].strip()
            # If the file was renamed (e.g. R  orig -> dest), extract the destination path
            if " -> " in filepath:
                filepath = filepath.split(" -> ")[1].strip()
            if code in conflict_codes:
                unmerged.append((code, filepath))
    return unmerged


def get_staged_files(root: Path) -> List[str]:
    """Return the list of currently staged files."""
    proc = run_cmd(["git", "diff", "--cached", "--name-only"], cwd=root, check=False)
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def is_path_excluded(rel_path: str) -> bool:
    """Check if a relative path should be excluded based on configured rules."""
    norm_path = rel_path.replace("\\", "/").strip("/")

    # Never exclude explicitly protected files
    if norm_path in PROTECTED_FILES:
        return False

    # Individual files
    for exc_file in EXCLUDED_FILES:
        if norm_path == exc_file:
            return True

    # Fully excluded directories
    for exc_dir in EXCLUDED_DIRS:
        norm_dir = exc_dir.strip("/")
        if norm_path == norm_dir or norm_path.startswith(norm_dir + "/"):
            return True

    # Partially excluded directories
    for part_dir, config in PARTIALLY_EXCLUDED_DIRS.items():
        norm_part = part_dir.strip("/")
        if norm_path == norm_part:
            return False
        if norm_path.startswith(norm_part + "/"):
            if norm_path not in config.get("keep", []):
                return True

    return False


def purge_excluded_items(root: Path) -> List[str]:
    """
    Remove all excluded files/directories from the Git index (resolving conflicts)
    and from the local working tree. Return the list of purged items.
    """
    removed_items: List[str] = []

    # 1. Process files currently in index or in conflict state
    proc = run_cmd(["git", "status", "--porcelain"], cwd=root, check=False)
    all_status_files: List[str] = []
    for line in proc.stdout.splitlines():
        if len(line) >= 4:
            fp = line[3:].strip()
            if " -> " in fp:
                fp = fp.split(" -> ")[1].strip()
            all_status_files.append(fp)

    # Supplement with the list of staged files
    staged = get_staged_files(root)
    all_candidate_files = sorted(set(all_status_files + staged))

    for filepath in all_candidate_files:
        if is_path_excluded(filepath):
            # Remove from index and working tree (resolves conflicts)
            run_cmd(["git", "rm", "-f", "--ignore-unmatch", filepath], cwd=root, check=False)
            removed_items.append(filepath)

    # 2. Globally remove excluded directories from Git index
    for exc_dir in EXCLUDED_DIRS:
        run_cmd(["git", "rm", "-rf", "--ignore-unmatch", exc_dir], cwd=root, check=False)

    # 3. Remove individual excluded files from Git index
    for exc_file in EXCLUDED_FILES:
        run_cmd(["git", "rm", "-f", "--ignore-unmatch", exc_file], cwd=root, check=False)

    # 4. Handle partially excluded directory doc/data-analysis
    for part_dir, cfg in PARTIALLY_EXCLUDED_DIRS.items():
        dir_path = root / part_dir
        if dir_path.is_dir():
            for item in dir_path.iterdir():
                rel_item = str(item.relative_to(root)).replace("\\", "/")
                if rel_item not in cfg.get("keep", []):
                    run_cmd(["git", "rm", "-rf", "--ignore-unmatch", rel_item], cwd=root, check=False)
                    if item.is_file() or item.is_symlink():
                        try:
                            item.unlink()
                            removed_items.append(rel_item)
                        except OSError:
                            pass
                    elif item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                        removed_items.append(rel_item)

    # 5. Physical cleanup on disk to eliminate untracked leftovers
    for exc_dir in EXCLUDED_DIRS:
        full_dir = root / exc_dir
        if full_dir.exists():
            shutil.rmtree(full_dir, ignore_errors=True)
            if exc_dir not in removed_items:
                removed_items.append(exc_dir)

    for exc_file in EXCLUDED_FILES:
        full_file = root / exc_file
        if full_file.exists():
            try:
                full_file.unlink()
                if exc_file not in removed_items:
                    removed_items.append(exc_file)
            except OSError:
                pass

    return sorted(list(set(removed_items)))


def main():
    parser = argparse.ArgumentParser(
        description="Automated merge from 'main-full' to 'main', excluding teacher/test/dev files."
    )
    parser.add_argument(
        "--source",
        default="main-full",
        help="Source branch to merge from (default: main-full)",
    )
    parser.add_argument(
        "--target",
        default="main",
        help="Target branch to merge into (default: main)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate merge and cleanup, then abort the merge (git merge --abort)",
    )
    parser.add_argument(
        "--no-commit",
        action="store_true",
        help="Perform merge and cleanup without creating the final commit",
    )
    parser.add_argument(
        "--no-switch-back",
        action="store_true",
        help="Stay on the target branch after successful commit instead of returning to the initial branch",
    )
    parser.add_argument(
        "-m",
        "--message",
        default="Merge branch '{source}' into {target} (excluding teacher/dev files)",
        help="Merge commit message",
    )
    args = parser.parse_args()

    root = get_git_root()
    initial_branch = get_current_branch(root)

    log_header("Pre-flight Checks")
    log_info(f"Repository root : {root}")
    log_info(f"Current branch  : {initial_branch}")

    # Verify working tree status
    if not is_working_tree_clean(root):
        log_error(
            "Working tree has uncommitted changes on tracked files.\n"
            "Please commit or stash your changes before running the merge."
        )
        sys.exit(1)
    log_success("Working tree is clean.")

    # Check branch availability
    branches_proc = run_cmd(["git", "branch", "--list"], cwd=root)
    existing_branches = [b.strip("* ").strip() for b in branches_proc.stdout.splitlines()]

    if args.source not in existing_branches:
        log_error(f"Source branch '{args.source}' does not exist locally.")
        sys.exit(1)
    if args.target not in existing_branches:
        log_error(f"Target branch '{args.target}' does not exist locally.")
        sys.exit(1)

    # Switch to target branch if needed
    if initial_branch != args.target:
        log_info(f"Switching from '{initial_branch}' to '{args.target}'...")
        run_cmd(["git", "checkout", args.target], cwd=root)
        log_success(f"Now on branch '{args.target}'.")

    # Trigger merge
    log_header(f"Merging '{args.source}' into '{args.target}'")
    log_info(f"Executing: git merge --no-commit --no-ff {args.source}")
    merge_proc = run_cmd(
        ["git", "merge", "--no-commit", "--no-ff", args.source],
        cwd=root,
        check=False,
    )

    if merge_proc.returncode == 0:
        log_success("Initial merge completed without automatic conflicts.")
    else:
        log_warn(
            "Conflicts were reported by Git during initial merge.\n"
            "   (This is expected for files deleted in main and modified in main-full)."
        )

    # Automatic exclusion resolution and cleanup
    log_header("Purging and excluding teacher/dev items")
    removed_items = purge_excluded_items(root)
    log_success(f"{len(removed_items)} excluded item(s) purged from index and disk.")
    if removed_items:
        for item in removed_items[:15]:
            print(f"  - Excluded: {item}")
        if len(removed_items) > 15:
            print(f"  ... and {len(removed_items) - 15} more items.")

    # Check for remaining conflicts
    log_header("Checking for remaining conflicts")
    unmerged = get_unmerged_files(root)
    real_conflicts = [fp for (code, fp) in unmerged if not is_path_excluded(fp)]

    if real_conflicts:
        log_error("LEGITIMATE conflicts persist on preserved student files:")
        for conflict_path in real_conflicts:
            print(f"  {Colors.FAIL}✖ Conflict: {conflict_path}{Colors.ENDC}")
        print("\n" + Colors.WARNING + "Instructions:" + Colors.ENDC)
        print("  1. Manually resolve conflicts in the files listed above.")
        print("  2. Mark them as resolved: git add <file>")
        print("  3. Finalize the merge: git commit")
        print("  (To abort the merge: git merge --abort)")
        sys.exit(1)
    else:
        log_success("No persistent conflicts. All exclusion-related conflicts have been resolved!")

    # Final Git index audit
    staged_files = get_staged_files(root)
    invalid_staged = [fp for fp in staged_files if is_path_excluded(fp)]
    if invalid_staged:
        log_warn(f"Audit: Detected {len(invalid_staged)} excluded file(s) still staged. Removing...")
        for bad_fp in invalid_staged:
            run_cmd(["git", "rm", "-f", "--ignore-unmatch", bad_fp], cwd=root, check=False)
            full_p = root / bad_fp
            if full_p.exists():
                try:
                    full_p.unlink()
                except OSError:
                    pass
        staged_files = get_staged_files(root)

    # Verify protected notebook is intact
    protected_notebook = root / "doc/data-analysis/datacrunch_notebook.md"
    if not protected_notebook.exists():
        log_error(f"Protected file missing: {protected_notebook}")
        log_warn("Emergency abort of merge...")
        run_cmd(["git", "merge", "--abort"], cwd=root, check=False)
        sys.exit(1)
    log_success("Security audit passed (protected files intact, 0 excluded files staged).")

    # Dry-Run Mode
    if args.dry_run:
        log_header("Simulation Mode (--dry-run)")
        log_info("Files modified / added in 'main' ready to be validated:")
        for sf in staged_files[:20]:
            print(f"  + {sf}")
        if len(staged_files) > 20:
            print(f"  ... and {len(staged_files) - 20} more files.")
        log_info("Aborting merge to restore original state...")
        run_cmd(["git", "merge", "--abort"], cwd=root, check=False)
        if initial_branch != args.target:
            run_cmd(["git", "checkout", initial_branch], cwd=root, check=False)
        log_success("Simulation complete. Repository restored to original state.")
        sys.exit(0)

    # No-Commit Mode
    if args.no_commit:
        log_header("No-Commit Mode (--no-commit)")
        log_success("Merge and cleanup completed. Changes remain staged.")
        log_info(f"{len(staged_files)} file(s) ready to commit.")
        log_info("You can review them with 'git diff --cached' and finalize with 'git commit'.")
        sys.exit(0)

    # Final Commit
    log_header("Finalizing Merge")
    commit_msg = args.message.format(source=args.source, target=args.target)
    commit_proc = run_cmd(["git", "commit", "-m", commit_msg], cwd=root, check=False)

    if commit_proc.returncode == 0:
        log_success("Merge completed and committed successfully!")
        log_info(f"Commit message : \"{commit_msg}\"")
        rev_proc = run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=root)
        log_info(f"HEAD commit    : {rev_proc.stdout.strip()}")
        log_info(f"Total files    : {len(staged_files)}")

        # Switch back to initial/source branch so merge_main_full.py remains present on working branch
        if not args.no_switch_back and initial_branch != args.target:
            log_info(f"Switching back to branch '{initial_branch}'...")
            run_cmd(["git", "checkout", initial_branch], cwd=root)
            log_success(f"Returned to branch '{initial_branch}'.")
    else:
        log_error(f"Error during commit:\n{commit_proc.stderr}")
        sys.exit(1)


if __name__ == "__main__":
    main()
