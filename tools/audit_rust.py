"""Audit Rust module/function documentation and optionally source-function execution."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from tree_sitter import Language, Parser
import tree_sitter_rust


def preceding(node):
    """Yield attributes and comments immediately preceding a Rust declaration."""
    prev = node.prev_named_sibling
    while prev and prev.type in {"attribute_item", "line_comment", "block_comment"}:
        yield prev.text
        prev = prev.prev_named_sibling


def inner_docs(node):
    """Recognize inner rustdoc comments or a crate-level doc attribute."""
    return any(c.text.startswith((b"//!", b"/*!", b"#![doc")) for c in node.named_children)


def visit(node, path, test_only, functions, issues):
    """Check each declaration including private items, test modules and nested functions."""
    attrs = list(preceding(node))
    test_only = test_only or any(b"cfg(test)" in a or a == b"#[test]" for a in attrs)
    if node.type in {"function_item", "function_signature_item", "mod_item"}:
        name = node.child_by_field_name("name").text.decode()
        body = node.child_by_field_name("body")
        line = node.start_point.row + 1
        documented = any(a.startswith((b"///", b"/**", b"#[doc")) for a in attrs)
        if node.type == "mod_item" and body is None:
            # External module files receive their own root-documentation check below.
            documented = documented or (path.parent / (name + ".rs")).is_file() or (path.parent / name / "mod.rs").is_file()
        if not documented and not (body and inner_docs(body)):
            issues.append(f"{path}:{line} lacks documentation for {name}")
        if node.type == "function_item" and not test_only and path.parts[0] == "src" and "bin" not in path.parts:
            functions.append((path.resolve(), line, name))
    for child in node.named_children:
        visit(child, path, test_only, functions, issues)


def run(profile):
    """Check rustdoc throughout the shipped Rust targets and compare LLVM hits when supplied."""
    parser = Parser(Language(tree_sitter_rust.language()))
    functions, issues = [], []
    for folder in ("src", "tests", "examples"):
        for path in sorted(Path(folder).rglob("*.rs")):
            tree = parser.parse(path.read_bytes()).root_node
            if tree.has_error or not inner_docs(tree):
                issues.append(f"{path} has a syntax error or lacks module documentation")
            visit(tree, path, False, functions, issues)
    print(f"{len(functions)} production library function bodies")
    if profile:
        hits = defaultdict(int)
        for group in json.loads(Path(profile).read_text())["data"]:
            for f in group["functions"]:
                hits[Path(f["filenames"][0]).resolve(), f["regions"][0][0]] += f["count"]
        for path, line, name in functions:
            if not hits[path, line]:
                issues.append(f"{path}:{line} has no recorded execution of {name}")
    for issue in issues:
        print(issue)
    return bool(issues)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--coverage-json", help="llvm-cov export from this source tree")
    raise SystemExit(run(cli.parse_args().coverage_json))
