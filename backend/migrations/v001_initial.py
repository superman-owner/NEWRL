"""Initial durable control-plane schema."""


def upgrade(engine, metadata) -> None:
    metadata.create_all(engine)
