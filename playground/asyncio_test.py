import asyncio

async def task(name: str, timing: float) -> str:
    await asyncio.sleep(timing)
    return f"Task {name} done"

async def main() -> None:
    results = await asyncio.gather(
        task("A", 1),
        task("B", 1),
        task("C", 1)
    )
    print(results)

asyncio.run(main())   