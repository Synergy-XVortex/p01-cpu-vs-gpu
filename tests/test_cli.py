"""Command-line interface: exit codes and output (gate G4)."""

import json

from PIL import Image

from app.predict import EXIT_INVALID_INPUT, EXIT_OK, EXIT_SETUP_ERROR, main


def test_cli_prints_json_prediction(checkpoint_path, image_file, capsys):
    exit_code = main([str(image_file), "--weights", str(checkpoint_path), "--json"])

    assert exit_code == EXIT_OK
    document = json.loads(capsys.readouterr().out)
    assert document["predictions"][0]["image"] == str(image_file)
    assert document["latency_ms"]["total"] > 0


def test_cli_rejects_missing_image(checkpoint_path, tmp_path, capsys):
    exit_code = main([str(tmp_path / "absent.png"), "--weights", str(checkpoint_path)])

    assert exit_code == EXIT_INVALID_INPUT
    assert "Entrée invalide" in capsys.readouterr().err


def test_cli_rejects_wrong_size_unless_resize(checkpoint_path, tmp_path):
    large_image = tmp_path / "large.png"
    Image.new("RGB", (64, 48)).save(large_image)

    assert main([str(large_image), "--weights", str(checkpoint_path)]) == EXIT_INVALID_INPUT
    assert main([str(large_image), "--weights", str(checkpoint_path), "--resize"]) == EXIT_OK


def test_cli_rejects_non_image_file(checkpoint_path, tmp_path):
    text_file = tmp_path / "notes.png"
    text_file.write_text("not an image")
    assert main([str(text_file), "--weights", str(checkpoint_path)]) == EXIT_INVALID_INPUT


def test_cli_reports_missing_weights(image_file, tmp_path, capsys):
    exit_code = main([str(image_file), "--weights", str(tmp_path / "absent.pt")])

    assert exit_code == EXIT_SETUP_ERROR
    assert "Erreur de configuration" in capsys.readouterr().err
