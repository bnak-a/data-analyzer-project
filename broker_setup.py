"""Connect the options desk to your brokerage SIM account. Run it once, on your own computer:

    python broker_setup.py            # asks for the two keys, checks them, saves them
    python broker_setup.py --remove   # forget them: the desk goes back to its own pretend account

Alpaca's sim ("paper") account is free: sign up at https://alpaca.markets, open the Paper account, and create API
keys there. The keys are saved in your home folder, outside this project, readable only by you. Never put them in
this project, in GitHub or in a chat. Keys of a real account do not work here: only the sim address is used.
"""

import argparse
import getpass

from trading.broker import KEYS, Alpaca, BrokerError, save_keys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--remove", action="store_true", help="forget the saved keys")
    if ap.parse_args(argv).remove:
        KEYS.unlink(missing_ok=True)
        print("The saved keys are gone. The options desk uses its own pretend account again.")
        return 0
    print("Keys of your Alpaca PAPER account (what you type for the second one stays hidden).")
    key, secret = input("Key: ").strip(), getpass.getpass("Secret: ").strip()
    try:
        a = Alpaca(key, secret).account()
    except BrokerError as err:
        print(f"Not saved. {err}")
        return 1
    save_keys(key, secret)
    print(f"Connected to sim account {a['number']}, worth ${a['worth']:,.2f}. Keys saved in {KEYS}.")
    if a["level"] is not None and a["level"] < 3:
        print(f"Its options level is {a['level']}. Buying calls and puts needs level 2, and the put spread level 3. "
              "Change it on Alpaca's page under Account > Configure.")
    print("Start python app.py (again, if it is running) to use it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
