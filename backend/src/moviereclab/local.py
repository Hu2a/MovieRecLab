"""Local operator commands; passwords are prompted, never command-line arguments."""

import argparse
import getpass
from pathlib import Path

from .config import load_config
from .db.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['create-admin', 'promote-admin'])
    parser.add_argument('--username', required=True)
    parser.add_argument('--config', type=Path, default=Path('../configs/base.yaml'))
    args = parser.parse_args()
    from .api.auth import Credentials
    config = load_config(args.config)
    store = Store(config.artifacts.root/'day02'/config.dataset.name/'catalog.sqlite3')
    if args.action == 'create-admin':
        password = getpass.getpass('New administrator password: ')
        if password != getpass.getpass('Confirm password: '):
            raise ValueError('Passwords differ')
        credentials = Credentials(username=args.username, password=password)
        store.register(credentials.username, credentials.password)
    name = args.username.strip().casefold()
    with store.connect() as db:
        result = db.execute("UPDATE accounts SET role='admin' WHERE username_norm=?", (name,))
        if result.rowcount != 1:
            raise ValueError('Account not found; register first or use create-admin')
    print('Administrator ready:', name)


if __name__ == '__main__':
    main()
