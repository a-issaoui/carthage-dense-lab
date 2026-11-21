#!/usr/bin/env python3
"""Prepare the offline dependency directory of the second development set (N5 G751 a): what its JavaScript, Java and
Rust runners read, downloaded once and never by a run.

  gradle-8.7/   the Gradle distribution the exercises' wrapper names (services.gradle.org, checked against GRADLE_SHA256)
  gradle-ro/    Gradle's read-only module cache (GRADLE_RO_DEP_CACHE): the jars deps_recipe/build.gradle resolves
                (JUnit 5.10.0 through its BOM, AssertJ 3.25.1; RxJava 2.2.12 and org.json 20190722 for the two
                exercises that use them)
  js/           node_modules of deps_recipe/package.json at the exact versions of package-lock.json (`npm ci`,
                install scripts off): jest, babel-jest, @babel/core, core-js, the exercism babel preset
  cargo/        `cargo vendor` of deps_recipe/Cargo.toml at Cargo.lock, and the config.toml that makes it the only
                registry, at its path in the box

Everything fetched is untrusted. A step that must run code to fetch (gradle, npm, cargo) runs in a box that has the
network but sees only a new empty directory: no home directory, no repository (/home, /run, /tmp and /var are empty
mounts, the host is read-only). Nothing fetched is ever run outside a box. The directory is pinned by
e2e1.DEVSET2_DEPS_SHA256: this script prints the digest of what it wrote. gradle-ro holds Gradle's own metadata files
with the time of the fetch, so a new fetch gives new digests for that part: then the set is validated again
(build_devset2.py) and the pin updated.

  nice -n 19 python3 prepare_deps.py --out DEPS --work A_NEW_DIRECTORY   (DEPS: e2e1.DEVSET2_DEPS)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RECIPE = HERE / "deps_recipe"
GRADLE = "gradle-8.7"
GRADLE_URL = f"https://services.gradle.org/distributions/{GRADLE}-bin.zip"
GRADLE_SHA256 = "544c35d6bd849ae8a5ed0bcea39ba677dc40f49df7d1835561582da2009b961d"  # the distribution's own .sha256
DEPS_AT = "/run/devset2_deps"
PROBE = {"src/main/java/A.java": "public class A { public static int f() { return 1; } }\n",
         "src/test/java/ATest.java": "import org.junit.jupiter.api.Test;\n"
                                     "import static org.assertj.core.api.Assertions.assertThat;\n"
                                     "public class ATest {\n    @Test\n    public void t() { assertThat(A.f())"
                                     ".isEqualTo(1); }\n}\n"}
CARGO_CONFIG = ('[source.crates-io]\nreplace-with = "vendored-sources"\n\n[source.vendored-sources]\n'
                f'directory = "{DEPS_AT}/cargo/vendor"\n')


def load_e2e1():
    spec = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def net_box(fetch: Path, ro: Path | None, argv: list[str], cwd: str) -> None:
    """Run argv with the network, seeing only `fetch` (writable, at /tmp/fetch) and `ro` (read-only, at /tmp/tool)."""
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/home", "--tmpfs", "/run",
           "--tmpfs", "/tmp", "--tmpfs", "/var", "--bind", str(fetch), "/tmp/fetch"]
    if ro:
        cmd += ["--ro-bind", str(ro), "/tmp/tool"]
    subprocess.run([*cmd, "--unshare-pid", "--die-with-parent", "--chdir", cwd, "env", "-i", "PATH=/usr/bin",
                    "HOME=/tmp/fetch/home", "LANG=C.UTF-8", *argv], check=True, stdin=subprocess.DEVNULL)


def gradle_dist(work: Path, out: Path) -> None:
    zip_path = work / f"{GRADLE}-bin.zip"
    if not zip_path.is_file():
        with urllib.request.urlopen(GRADLE_URL, timeout=120) as r, zip_path.open("wb") as f:  # data: never run here
            shutil.copyfileobj(r, f)
    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if sha != GRADLE_SHA256:
        raise SystemExit(f"{zip_path}: sha256 {sha}, expected {GRADLE_SHA256}")
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            dest = (out / info.filename).resolve()
            if not dest.is_relative_to(out.resolve()):
                raise SystemExit(f"{zip_path}: {info.filename} leaves the archive's directory")
            z.extract(info, out)
            if not info.is_dir():
                os.chmod(dest, 0o755 if (info.external_attr >> 16) & 0o111 else 0o644)


def gradle_jars(work: Path, out: Path) -> None:
    fetch = work / "java"
    for name, text in PROBE.items():
        (fetch / "proj" / name).parent.mkdir(parents=True, exist_ok=True)
        (fetch / "proj" / name).write_text(text)
    shutil.copyfile(RECIPE / "build.gradle", fetch / "proj/build.gradle")
    net_box(fetch, out / GRADLE, ["GRADLE_USER_HOME=/tmp/fetch/gh", "/tmp/tool/bin/gradle", "--no-daemon",
                                  "--console=plain", "test"], "/tmp/fetch/proj")
    drop = shutil.ignore_patterns("*.lock", "gc.properties")
    for part in ("files-2.1", "metadata-2.106"):
        shutil.copytree(fetch / "gh/caches/modules-2" / part, out / "gradle-ro/modules-2" / part, ignore=drop)


def node_modules(work: Path, out: Path) -> None:
    fetch = work / "js"
    (fetch / "js").mkdir(parents=True)
    for name in ("package.json", "package-lock.json"):
        shutil.copyfile(RECIPE / name, fetch / "js" / name)
    net_box(fetch, None, ["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"], "/tmp/fetch/js")
    shutil.copytree(fetch / "js", out / "js", symlinks=True)


def crates(work: Path, out: Path) -> None:
    fetch = work / "rust"
    (fetch / "u/src").mkdir(parents=True)
    (fetch / "u/src/lib.rs").write_text("")
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(RECIPE / name, fetch / "u" / name)
    net_box(fetch, None, ["CARGO_HOME=/tmp/fetch/cargo-home", "cargo", "vendor", "--locked", "--versioned-dirs",
                          "/tmp/fetch/vendor"], "/tmp/fetch/u")
    (out / "cargo").mkdir()
    shutil.copytree(fetch / "vendor", out / "cargo/vendor")
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(RECIPE / name, out / "cargo" / name)
    (out / "cargo/config.toml").write_text(CARGO_CONFIG)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the dependency directory to create (must not exist)")
    ap.add_argument("--work", type=Path, required=True, help="a new directory for the fetches")
    a = ap.parse_args()
    out, work = a.out.resolve(), a.work.resolve()
    out.mkdir(parents=True)
    work.mkdir(parents=True, exist_ok=True)
    gradle_dist(work, out)
    gradle_jars(work, out)
    node_modules(work, out)
    crates(work, out)
    e2e1 = load_e2e1()
    sha, parts = e2e1.deps_sha256(out)
    print(json.dumps({"deps": str(out), "sha256": sha, "parts": parts}, indent=1))


if __name__ == "__main__":
    main()
