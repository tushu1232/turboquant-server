#!/usr/bin/env python3
"""
scripts/release.py
==================
Automates version tagging for a new release.

Usage:
    python scripts/release.py 1.3.0                  # full release
    python scripts/release.py 1.3.0-rc.1             # release candidate
    python scripts/release.py --dry-run 1.3.0        # preview only

What it does:
    1. Verifies the working tree is clean
    2. Confirms CHANGELOG.md has an entry for the version
    3. Creates an annotated git tag
    4. Pushes the tag (which triggers the release workflow)

Requires: git
"""

import subprocess
import sys
import re
import argparse
from pathlib import Path


def run(cmd, capture=False):
    result = subprocess.run(
        cmd, shell=True, text=True,
        capture_output=capture,
    )
    if result.returncode != 0:
        print(f"❌ Command failed: {cmd}")
        if result.stderr:
            print(result.stderr)
        sys.exit(1)
    return result.stdout.strip() if capture else None


def check_clean_tree():
    status = subprocess.run(
        "git status --porcelain", shell=True, capture_output=True, text=True
    ).stdout.strip()
    if status:
        print("❌ Working tree is not clean. Commit or stash changes first.")
        print(status)
        sys.exit(1)
    print("✅ Working tree is clean")


def check_on_main():
    branch = subprocess.run(
        "git rev-parse --abbrev-ref HEAD", shell=True, capture_output=True, text=True
    ).stdout.strip()
    if branch not in ("main", "master"):
        print(f"⚠️  Not on main branch (current: {branch})")
        if input("Continue anyway? [y/N] ").lower() != "y":
            sys.exit(0)
    else:
        print(f"✅ On branch: {branch}")


def check_changelog(version):
    changelog = Path("CHANGELOG.md").read_text()
    # Look for ## [version] or ## [vVERSION]
    pattern = rf"## \[{re.escape(version)}\]"
    if not re.search(pattern, changelog):
        print(f"❌ CHANGELOG.md has no entry for [{version}]")
        print(f"   Add a ## [{version}] section before tagging.")
        sys.exit(1)
    print(f"✅ CHANGELOG.md has entry for [{version}]")


def tag_exists(tag):
    result = subprocess.run(
        f"git tag -l {tag}", shell=True, capture_output=True, text=True
    )
    return tag in result.stdout.split()


def create_and_push_tag(version, dry_run):
    tag = f"v{version}"

    if tag_exists(tag):
        print(f"❌ Tag {tag} already exists")
        sys.exit(1)

    # Extract changelog section for tag message
    changelog = Path("CHANGELOG.md").read_text()
    pattern = rf"## \[{re.escape(version)}\].*?(?=\n## |\Z)"
    match = re.search(pattern, changelog, re.DOTALL)
    tag_msg = match.group(0).strip() if match else f"Release {tag}"
    # Trim to first 500 chars for tag message
    if len(tag_msg) > 500:
        tag_msg = tag_msg[:497] + "..."

    print(f"\n📦 Creating tag: {tag}")
    print(f"   Message preview: {tag_msg[:100]}...")

    if dry_run:
        print("\n🔍 DRY RUN — no tag created")
        print(f"   Would run: git tag -a {tag} -m '...'")
        print(f"   Would run: git push origin {tag}")
        print(f"\n   This would trigger: .github/workflows/release.yml")
        return

    # Create annotated tag
    msg_escaped = tag_msg.replace("'", "'\"'\"'")
    run(f"git tag -a {tag} -m '{msg_escaped}'")
    print(f"✅ Created tag {tag}")

    # Push tag
    print(f"🚀 Pushing tag to origin...")
    run(f"git push origin {tag}")
    print(f"✅ Pushed {tag} → GitHub Actions release workflow triggered")

    # Print GitHub Actions URL
    remote = subprocess.run(
        "git remote get-url origin", shell=True, capture_output=True, text=True
    ).stdout.strip()
    # Convert git@github.com:org/repo.git → https://github.com/org/repo
    if remote.startswith("git@"):
        remote = remote.replace("git@github.com:", "https://github.com/").replace(".git", "")
    print(f"\n🔗 Monitor: {remote}/actions")
    print(f"🔗 Release: {remote}/releases/tag/{tag}")


def main():
    parser = argparse.ArgumentParser(description="Create and push a release tag")
    parser.add_argument("version", help="Version number, e.g. 1.3.0 or 1.3.0-rc.1")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview what would happen without creating the tag")
    args = parser.parse_args()

    version = args.version.lstrip("v")  # strip leading v if provided
    semver_re = r"^\d+\.\d+\.\d+(-rc\.\d+)?$"
    if not re.match(semver_re, version):
        print(f"❌ Invalid version format: {version}")
        print("   Use semantic versioning: 1.2.0 or 1.2.0-rc.1")
        sys.exit(1)

    print(f"\n{'═' * 50}")
    print(f"  TurboQuant Release — v{version}")
    print(f"{'═' * 50}\n")

    check_clean_tree()
    check_on_main()
    check_changelog(version)
    create_and_push_tag(version, args.dry_run)

    if not args.dry_run:
        print(f"\n✅ Release v{version} is underway!")
        print("   GitHub Actions will:")
        print("   1. Run unit tests (gate)")
        print("   2. Verify paper coverage 58/58 (gate)")
        print("   3. Build source tarball")
        print("   4. Build + push Docker image")
        print("   5. Create GitHub Release with changelog")


if __name__ == "__main__":
    main()
