"""Reads passwords from the macOS keychain."""

import asyncio


async def password_read(service: str, account: str) -> str | None:
    """Return the password of a keychain item, or None when `security` fails,
    for example because the item does not exist or the user refuses access."""
    process = await asyncio.create_subprocess_exec(
        "security", "find-generic-password", "-s", service, "-a", account,
        "-w", stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL)
    password, _ = await process.communicate()
    return password.decode().rstrip("\n") if process.returncode == 0 else None
