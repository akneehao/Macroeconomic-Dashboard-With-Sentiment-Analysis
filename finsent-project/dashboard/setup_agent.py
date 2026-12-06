"""Set up (or update) the Macro Desk analyst on your Anthropic account.

    python dashboard/setup_agent.py           # create the first time; update after editing agent_spec.py
    python dashboard/setup_agent.py --show    # print the definition without calling the API

For CHAT_PROVIDER=anthropic only (Gemini needs no setup). Creates a Managed
Agents environment and agent and saves their IDs to dashboard/.agent.json,
which the AI Analyst page reads. The page's own "Set up the analyst" button
does the same thing. Needs ANTHROPIC_API_KEY (in the environment or the .env file).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from macrodesk import agent_spec, analyst, settings  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", action="store_true", help="print the environment and agent definitions and exit")
    args = parser.parse_args()

    if args.show:
        print(json.dumps({"environment": agent_spec.environment_params(), "agent": agent_spec.agent_params()},
                         indent=2, ensure_ascii=False))
        return
    settings.load_env()
    if settings.chat_provider() != "anthropic":
        sys.exit(f"CHAT_PROVIDER is {settings.chat_provider()!r} in the .env file, which needs no setup: "
                 "just open the AI Analyst page. This script only sets up the Claude analyst.")
    if not analyst.has_credentials():
        sys.exit("No Anthropic credentials found. Put ANTHROPIC_API_KEY=... in the .env file "
                 "(see .env.example) or set it in your environment.")
    cfg = analyst.sync_agent(analyst.make_client())
    if cfg.dropped_domains:
        print(f"Domains the API refused for the web tools (left out): {', '.join(cfg.dropped_domains)}")
    print(f"Saved the IDs to {analyst.CONFIG_PATH}. Open the AI Analyst page to start a conversation.")


if __name__ == "__main__":
    main()
