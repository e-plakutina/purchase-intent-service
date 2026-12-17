"""
Тест проверяет интеграцию с базой данных.
"""

import os

import psycopg
import pytest

DATABASE_URL = os.getenv("DATABASE_URL")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not DATABASE_URL, reason="нужен Postgres: задайте DATABASE_URL"),
]


def test_prediction_is_logged(client, good_row):
    response = client.post("/v1/predict", json=good_row)
    assert response.status_code == 200
    body = response.json()

    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT model_version, score, features, response_code "
            "FROM predictions "
            "WHERE request_id = %s",
            (body["request_id"],),
        ).fetchone()

    assert row is not None
    assert row[0] == body["model_version"]
    assert row[1] == pytest.approx(body["score"])
    assert row[2] == good_row
    assert row[3] == 200


def test_invalid_prediction_is_logged(client, good_row):
    bad_row = {**good_row, "Informational": -1}
    response = client.post("/v1/predict", json=bad_row)

    assert response.status_code == 422

    request_id = response.headers["X-Request-Id"]

    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT model_version, score, features, response_code "
            "FROM predictions "
            "WHERE request_id = %s",
            (request_id,),
        ).fetchone()

    assert row is not None
    assert row[0] == client.app.state.version
    assert row[1] is None
    assert row[2] == bad_row
    assert row[3] == 422
