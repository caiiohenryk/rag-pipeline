from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable

from rag_chatbot.config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER


def connect_graph():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
    except (ServiceUnavailable, AuthError) as error:
        driver.close()
        raise RuntimeError(
            f"Neo4j não está disponível em {NEO4J_URI}. "
            "Rode docker compose up -d neo4j e confira usuário e senha."
        ) from error
    return driver
