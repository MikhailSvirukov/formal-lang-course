import pytest

from project.task11 import nodes_count, program_to_tree, tree_to_program


@pytest.mark.parametrize(
    "program",
    [
        "",
        "let g is graph",
        'add edge (1, "a", 2) to g',
        'let q = ("a" . q . "b") | "c"^[1..3]',
        (
            "let r = for v in [1, 2] for u in [3] "
            "return u, v where u reachable from v in g by q"
        ),
        '\n\tlet g is graph\r\nadd edge ( 1 , "a" , 2 ) to g  \n',
        "let g is graph <EOF>\n",
    ],
)
def test_program_round_trip_preserves_source(program):
    tree, valid = program_to_tree(program)

    assert valid
    assert tree_to_program(tree) == program

    restored_tree, restored_valid = program_to_tree(tree_to_program(tree))
    assert restored_valid
    assert nodes_count(restored_tree) == nodes_count(tree)


@pytest.mark.parametrize(
    "program",
    [
        "let g is",
        "let = 1",
        "let x = 01",
        'let x = "ab"',
        "let x = []",
        'let x = "a"^[..3]',
        "add vertices [1] to g",
        "let r = return u where u reachable from v in g",
    ],
)
def test_invalid_program_is_reported_without_diagnostics(program, capsys):
    _, valid = program_to_tree(program)

    assert not valid
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_nodes_count_includes_rules_terminals_and_eof():
    tree, valid = program_to_tree("let g is graph")

    assert valid
    assert nodes_count(tree) == 8


def test_regular_expression_precedence():
    tree, valid = program_to_tree('let q = "a" | "b" & "c" . "d"^[1..2]')

    assert valid
    union = tree.stmt(0).bind().expr().regexp()
    intersection = union.intersection(1)
    concatenation = intersection.concatenation(1)
    repetition = concatenation.repetition(1)

    assert union.getChild(1).getText() == "|"
    assert intersection.getChild(1).getText() == "&"
    assert concatenation.getChild(1).getText() == "."
    assert repetition.getChild(1).getText() == "^"
