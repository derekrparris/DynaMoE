#!/usr/bin/env python3
"""The one place the Inkling 2 tools decide WHICH snapshot directory to run on.

Six producers under `Tools/` load the checkpoint, and they used to read that
setting through three different spellings -- `INKLING_SNAPSHOT` in
`inkling2_goldens.py`, `inkling2_logits_ref.py` and
`inkling2_reference_profile.py`, `INKLING2_SNAPSHOT` in
`inkling2_tool_goldens.py`, and `INKLING_SNAPSHOT`-then-`INKLING2_SNAPSHOT` in
`inkling2_vision_goldens.py`. A shell that exported the spelling one of them
read got the pin from that script and the pinned default from the rest, so a run
could mix two checkpoints' numbers while every dump still said which one IT
used.

The canonical name is therefore `INKLING_SNAPSHOT`, and `INKLING2_SNAPSHOT` is
kept as a documented ALIAS so an existing shell keeps working: it is read only
when the canonical variable is unset, so the two spellings can never disagree
about one run. Set the canonical name in anything new.

`resolve_snapshot` is the second half of the same rule, and it lives here for
the same reason: a pin names a DIRECTORY, and a directory only exists once that
revision has been downloaded. Falling back to "the one snapshot here" turned a
missing download into a silent substitution, and a dump produced from another
revision is numbers from a different model that every gate downstream reads as
the validated one's -- so the substitution REFUSES unless the operator sets
`INKLING_ALLOW_OTHER_SNAPSHOT=1` and labels the result as unvalidated.

Importing this module needs nothing but the standard library, so it stays
importable on a machine with neither torch nor the checkpoint -- which is what
lets every producer's torch-free `--selftest` import it.
"""
import os
import sys

# The canonical spelling. Every tool reads the snapshot directory through
# `snapshot_from_environment`, and anything new should set THIS name.
SNAPSHOT_ENV = "INKLING_SNAPSHOT"

# Older spellings, read only when the canonical name is unset (see the module
# docstring). `inkling2_tool_goldens.py` is the one that shipped this name, so a
# shell written for it has to keep working.
SNAPSHOT_ENV_ALIASES = ("INKLING2_SNAPSHOT",)

# The hub path a download of the pinned revision produces, relative to
# `$HOME/.cache/huggingface/hub`. `ed40e7da...` was pinned in these tools for a
# while and is NOT published: a fresh machine has no such directory, so every
# run died in `from_pretrained` on a path nothing had created. The name is the
# same one `Inkling2PublishedTensorTests.snapshotRelativePath` pins, and
# `Inkling2CheckpointIdentity` is what decides whether the bytes are the
# validated checkpoint -- a directory name is a convenience, not identity.
PINNED_RELATIVE_PATH = (
    "models--thinkingmachines--Inkling-2-Mini/"
    "snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
)

# Only an operator debugging the capture sets this: it turns the refusal below
# into a warning, so a run against a different revision produces dumps that say
# they are not the validated checkpoint's.
ALLOW_OTHER_SNAPSHOT_ENV = "INKLING_ALLOW_OTHER_SNAPSHOT"


def pinned_snapshot():
    """The pinned revision's absolute path, whether or not it is downloaded."""
    return os.path.expanduser(
        os.path.join("~/.cache/huggingface/hub", PINNED_RELATIVE_PATH)
    )


def snapshot_from_environment():
    """The snapshot directory this run was asked for, or the pin.

    CANONICAL name first, the documented alias second, the pinned hub path last
    -- one rule for every tool, so two scripts a shell drives cannot disagree
    about which checkpoint they are measuring. A value that names only the
    repo (`models--...`) rather than a snapshot inside it is what the hub's own
    checkout tools print, and `from_pretrained` cannot load it, so it is refused
    here rather than by a loader whose message does not mention the variable.
    """
    for name in (SNAPSHOT_ENV,) + SNAPSHOT_ENV_ALIASES:
        value = os.environ.get(name)
        if not value:
            continue
        resolved = os.path.abspath(os.path.expanduser(value))
        if os.path.basename(resolved) == PINNED_RELATIVE_PATH.split("/")[0]:
            raise SystemExit(
                f"{name} names the hub REPOSITORY directory ({resolved}), not a snapshot "
                "inside it. Point it at one of its `snapshots/<revision>` directories."
            )
        if name != SNAPSHOT_ENV:
            print(
                f"note: {name} is a deprecated spelling; set {SNAPSHOT_ENV} instead "
                "(both are accepted, and the canonical name wins)."
            )
        return resolved
    return pinned_snapshot()


def resolve_snapshot(pinned, argv=None):
    """The pinned directory, and NOTHING ELSE unless the operator says so.

    A pin names a DIRECTORY, and a directory only exists once that revision has
    been downloaded -- which is how a pin to an unpublished revision turned every
    checkpoint-gated case into a silent skip (slice 82). The pin is therefore
    the first choice, and it used to fall back to "the one snapshot here" with a
    `note:` line.

    That substitution is a defect in a TOOL WHOSE OUTPUT IS A CONFORMANCE
    GOLDEN: the Swift side verifies the checkpoint's own identity
    (`Inkling2CheckpointIdentity`), and a producer does not, so a dump taken
    against a different revision is numbers from a different model that every
    gate downstream would read as the validated one's. A one-line note is not a
    warning about that.

    So the substitution REFUSES unless `INKLING_ALLOW_OTHER_SNAPSHOT=1`, and says
    what it is running against when it is given. With no snapshot at all the
    pinned path is returned, so `from_pretrained` fails naming it.
    """
    if os.path.isdir(pinned):
        return pinned
    # A torch-free `--selftest` uses no checkpoint, and it and `--help` are the two
    # modes that must work on any machine: resolving a snapshot at import time
    # turned a missing download into a refusal that killed them before `main()` or
    # argparse could run.
    arguments = sys.argv if argv is None else argv
    if {"--selftest", "--help", "-h"} & set(arguments):
        return pinned
    root = os.path.dirname(pinned)
    if os.path.isdir(root):
        candidates = sorted(
            os.path.join(root, name) for name in os.listdir(root)
            if os.path.isdir(os.path.join(root, name))
        )
        if len(candidates) == 1:
            if os.environ.get(ALLOW_OTHER_SNAPSHOT_ENV) != "1":
                raise SystemExit(
                    f"ERROR: {pinned} is absent, and the only snapshot here is\n"
                    f"       {candidates[0]}\n"
                    "       which is NOT the pinned revision. A reference dump taken "
                    "from it is not the\n"
                    "       validated checkpoint's numbers, and nothing in the dump "
                    "says so.\n"
                    "       Download the pinned revision, or set "
                    f"{ALLOW_OTHER_SNAPSHOT_ENV}=1 to\n"
                    "       run against this one and label the result as "
                    "unvalidated."
                )
            print(
                f"WARNING: {pinned} is absent; running against {candidates[0]}, which is "
                "NOT the validated pin -- label any dump from this run as such."
            )
            return candidates[0]
    return pinned


def snapshot_name(path):
    """What a dump records as its provenance: the DIRECTORY NAME, not the path.

    Every Swift gate compares it with `inkling2SnapshotDirectory()
    .lastPathComponent` (`inkling2RequireReferenceSnapshot`), so the absolute
    path these producers used to record made all of them skip on every machine,
    including the one that wrote the dump. The name is also the only part that is
    stable between machines -- a home directory is not.
    """
    return os.path.basename(os.path.normpath(path))


def resolve_file_argument(path, what):
    """One command-line argument that names a FILE, resolved and shape-checked.

    `sys.argv[1]` is not a path: it is whatever the shell passed, so `-h` or a
    mistyped option used to become a filename (a fixture written to `./--help`),
    a relative path resolved against whatever directory the caller happened to be
    in, and a DIRECTORY failed inside `open()` with an `IsADirectoryError` that
    named neither the argument nor the tool. This resolves it against the
    caller's cwd -- the only root a command-line path can mean -- and refuses a
    directory, or a path whose parent does not exist, by name.

    It does NOT require the file to exist: an output path does not yet.
    """
    resolved = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(resolved):
        raise SystemExit(
            f"{what} is a directory ({resolved}); {what} names a FILE to write."
        )
    parent = os.path.dirname(resolved)
    if parent and not os.path.isdir(parent):
        raise SystemExit(
            f"{what} is {resolved}, whose directory {parent} does not exist; "
            "create it first so a failed write cannot leave a half-written golden "
            "somewhere else."
        )
    return resolved


def resolve_directory_argument(path, what):
    """One command-line argument that names an existing DIRECTORY."""
    resolved = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(resolved):
        raise SystemExit(
            f"{what} is a file ({resolved}); {what} names a DIRECTORY to write into."
        )
    if not os.path.isdir(resolved):
        raise SystemExit(
            f"{what} is {resolved}, which does not exist; {what} names a DIRECTORY "
            "that must already be there."
        )
    return resolved


def selftest():
    """Both halves on a scratch directory: no checkpoint, no torch, no hub."""
    import tempfile
    import shutil

    with tempfile.TemporaryDirectory() as scratch:
        pinned = os.path.join(scratch, "pinned")

        # The canonical name wins, the alias is accepted, and the pin is the
        # last resort -- the three spellings cannot disagree about one run.
        saved = {name: os.environ.pop(name, None)
                 for name in (SNAPSHOT_ENV,) + SNAPSHOT_ENV_ALIASES}
        saved_allow = os.environ.pop(ALLOW_OTHER_SNAPSHOT_ENV, None)
        try:
            assert snapshot_from_environment() == pinned_snapshot(), (
                "an unset environment did not fall back to the pin"
            )
            os.environ[SNAPSHOT_ENV_ALIASES[0]] = scratch + "/alias"
            assert snapshot_from_environment() == os.path.abspath(scratch + "/alias"), (
                "the deprecated spelling was not honoured"
            )
            os.environ[SNAPSHOT_ENV] = scratch + "/canonical"
            assert snapshot_from_environment() == os.path.abspath(scratch + "/canonical"), (
                "the canonical name did not win over the alias"
            )
            # The repository directory the hub prints is not a snapshot.
            os.environ[SNAPSHOT_ENV] = scratch + "/" + PINNED_RELATIVE_PATH.split("/")[0]
            try:
                snapshot_from_environment()
            except SystemExit as error:
                assert "REPOSITORY directory" in str(error), error
            else:
                raise AssertionError("the hub repository directory was accepted")
        finally:
            for name in (SNAPSHOT_ENV,) + SNAPSHOT_ENV_ALIASES:
                os.environ.pop(name, None)
                if saved[name] is not None:
                    os.environ[name] = saved[name]
            if saved_allow is not None:
                os.environ[ALLOW_OTHER_SNAPSHOT_ENV] = saved_allow

        # The substitution rule: a pin that is absent with one other revision
        # beside it refuses, and says so; the operator's opt-in turns that into a
        # warning that names what is being run against.
        os.makedirs(os.path.join(scratch, "other"))
        try:
            resolve_snapshot(pinned, argv=[])
        except SystemExit as error:
            assert "NOT the pinned revision" in str(error), error
        else:
            raise AssertionError("a substitution was accepted without the opt-in")
        os.environ[ALLOW_OTHER_SNAPSHOT_ENV] = "1"
        try:
            assert resolve_snapshot(pinned, argv=[]) == os.path.join(scratch, "other"), (
                "the opt-in did not select the only snapshot present"
            )
        finally:
            os.environ.pop(ALLOW_OTHER_SNAPSHOT_ENV, None)
        # `--selftest` never resolves at all: it is the mode that runs anywhere.
        assert resolve_snapshot(pinned, argv=["--selftest"]) == pinned, (
            "the selftest path still tried to resolve a snapshot"
        )
        # A pin that IS present is used as-is, with or without a sibling.
        os.makedirs(pinned)
        assert resolve_snapshot(pinned, argv=[]) == pinned

        # The path rule: resolved against the cwd, and a wrong SHAPE is refused
        # by name rather than by an `open()` traceback.
        target = os.path.join(scratch, "out.json")
        assert resolve_file_argument(target, "the output path") == target
        try:
            resolve_file_argument(scratch, "the output path")
        except SystemExit as error:
            assert "is a directory" in str(error), error
        else:
            raise AssertionError("a directory was accepted as an output file")
        try:
            resolve_file_argument(os.path.join(scratch, "nope", "out.json"), "the output path")
        except SystemExit as error:
            assert "does not exist" in str(error), error
        else:
            raise AssertionError("an output path with a missing parent was accepted")
        assert resolve_directory_argument(scratch, "the fixture") == scratch
        with open(target, "w") as handle:
            handle.write("{}")  # a file, which a fixture directory is not
        try:
            resolve_directory_argument(target, "the fixture")
        except SystemExit as error:
            assert "is a file" in str(error), error
        else:
            raise AssertionError("a file was accepted as a fixture directory")
        try:
            resolve_directory_argument(os.path.join(scratch, "not-there"), "the fixture")
        except SystemExit as error:
            assert "does not exist" in str(error), error
        else:
            raise AssertionError("a nonexistent directory was accepted")

        # `snapshot_name` is what a dump records, and it is never a path.
        assert snapshot_name("/a/b/c9d0283") == "c9d0283"
        assert "/" not in snapshot_name(pinned)

    print(
        "selftest: the snapshot directory is read through one canonical name "
        f"({SNAPSHOT_ENV}) with {', '.join(SNAPSHOT_ENV_ALIASES)} as a documented "
        "alias and the pin as the fallback; a substitution without "
        f"{ALLOW_OTHER_SNAPSHOT_ENV} is refused; and a file/directory argument is "
        "resolved and shape-checked by name"
    )
    return 0


if __name__ == "__main__":
    sys.exit(selftest())
