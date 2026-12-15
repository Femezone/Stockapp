import json
import secrets
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / ".streamlit" / "secrets.toml"
DESTINATION = ROOT / ".streamlit" / "secrets.stockapp.toml"
REDIRECT_URI = "http://localhost:8502/oauth2callback"
REQUIRED_KEYS = ("client_id", "client_secret", "server_metadata_url")


def main():
    if DESTINATION.is_file():
        try:
            with DESTINATION.open("rb") as destination_file:
                dest_secrets = tomllib.load(destination_file)
            dest_auth = dest_secrets.get("auth", {})
            if all(dest_auth.get(k) for k in REQUIRED_KEYS):
                return
        except (OSError, tomllib.TOMLDecodeError):
            pass

    if not SOURCE.is_file():
        raise SystemExit(
            "Missing .streamlit/secrets.toml. Configure Google OAuth credentials "
            "there before launching stockapp."
        )

    with SOURCE.open("rb") as source_file:
        source_secrets = tomllib.load(source_file)
    auth = source_secrets.get("auth", {})
    missing = [key for key in REQUIRED_KEYS if not auth.get(key)]
    if missing:
        raise SystemExit(
            "Google OAuth configuration is incomplete in .streamlit/secrets.toml: "
            + ", ".join(missing)
        )

    cookie_secret = secrets.token_urlsafe(32)
    if DESTINATION.is_file():
        try:
            with DESTINATION.open("rb") as destination_file:
                previous_auth = tomllib.load(destination_file).get("auth", {})
            if previous_auth.get("cookie_secret"):
                cookie_secret = previous_auth["cookie_secret"]
        except (OSError, tomllib.TOMLDecodeError):
            pass

    stock_auth = {
        "redirect_uri": REDIRECT_URI,
        "cookie_secret": cookie_secret,
        **{key: auth[key] for key in REQUIRED_KEYS},
    }
    lines = []
    if source_secrets.get("GEMINI_API_KEY"):
        lines.append(f"GEMINI_API_KEY = {json.dumps(source_secrets['GEMINI_API_KEY'])}\n\n")

    lines.append("[auth]\n")
    lines.extend(f"{key} = {json.dumps(value)}\n" for key, value in stock_auth.items())

    for section_name in ("kite", "alerts"):
        section = source_secrets.get(section_name)
        if isinstance(section, dict) and section:
            lines.append(f"\n[{section_name}]\n")
            for key, value in section.items():
                if value:
                    lines.append(f"{key} = {json.dumps(value)}\n")

    DESTINATION.write_text("".join(lines), encoding="utf-8")
    print(f"Prepared stockapp Google OAuth callback: {REDIRECT_URI}")


if __name__ == "__main__":
    main()
