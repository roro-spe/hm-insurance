import asyncio
import os
import selectors
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

load_dotenv()

from app.core.config import settings

SCHEMAS = ("public", "checkpoint")


async def main():
    pool = AsyncConnectionPool(
        conninfo=settings.db.checkpoint_url,
        min_size=1,
        max_size=5,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
        },
        open=False,
    )
    await pool.open()
    await pool.wait()
    print("检查点 DB:", settings.db.checkpoint_url)
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    print("SETUP_OK")
    # 列出建出的表
    async with pool.connection() as conn:
        cur = await conn.execute(
            "select schemaname, tablename from pg_tables where schemaname = any(%s) order by schemaname, tablename",
            (list(SCHEMAS),),
        )
        for row in await cur.fetchall():
            print("表:", row)
    await pool.close()


asyncio.run(main(), loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()))