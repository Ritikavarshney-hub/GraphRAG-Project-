"""Thin Neo4j driver wrapper: connection checks, parameterised read/write helpers."""

from __future__ import annotations

from typing import Any

from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable

from app.logging_config import get_logger

log = get_logger(__name__)


class GraphUnavailableError(RuntimeError):
    """Neo4j is not reachable or credentials are wrong."""


class Neo4jClient:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j") -> None:
        self.uri = uri
        self.database = database
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5)
            self.driver.verify_connectivity()
        except AuthError as exc:
            raise GraphUnavailableError(f"Neo4j authentication failed for user '{user}' at {uri}") from exc
        except (ServiceUnavailable, OSError, ValueError) as exc:
            raise GraphUnavailableError(f"Neo4j not reachable at {uri}: {exc}") from exc
        self.ensure_schema()

    def close(self) -> None:
        self.driver.close()

    def read(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(cypher, params, database_=self.database, routing_="r")
        return [r.data() for r in records]

    def write(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(cypher, params, database_=self.database)
        return [r.data() for r in records]

    def ensure_schema(self) -> None:
        self.write("CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE")
        self.write("CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)")

    def health(self) -> bool:
        try:
            self.driver.verify_connectivity()
            return True
        except Exception:
            return False
