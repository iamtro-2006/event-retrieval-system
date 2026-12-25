"""Resolve named source folders with rclone; create only producer destinations."""
import json
import subprocess
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs/drive_sources.json'


def drive_remote(rclone='rclone', config=None):
    """Choose a Drive remote by backend type without reading credentials."""
    command = [str(rclone)] + (['--config', str(config)] if config else [])
    listing = subprocess.check_output([*command, 'listremotes', '--long'], text=True)
    remotes = [line.split()[0] for line in listing.splitlines()
               if len(line.split()) >= 2 and line.split()[1] == 'drive']
    if len(remotes) == 1:
        return remotes[0]
    for preferred in ('iamtro:', 'gdrive:'):
        if preferred in remotes:
            return preferred
    raise RuntimeError('No unambiguous Drive remote in rclone.conf; set REMOTE to an existing Drive remote')


def source(dataset, key, rclone='rclone', config=None, remote=None, create=False):
    catalog = json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
    spec = catalog.get(dataset.lower())
    if spec is None:
        raise ValueError(f'No verified Drive source configuration for {dataset}')
    if spec.get(key):
        return spec[key]
    remote = remote or drive_remote(rclone, config)
    name = catalog.get('resolve_names', {}).get(key, key)
    command = [str(rclone)] + (['--config', str(config)] if config else [])
    command += ['--drive-root-folder-id', spec['root']]
    def find():
        listing = subprocess.check_output([*command, 'lsjson', remote, '--dirs-only'], text=True)
        return [entry['ID'] for entry in json.loads(listing) if entry['Name'] == name]
    matches = find()
    if not matches and create:
        subprocess.run([*command, 'mkdir', remote + name], check=True)
        matches = find()
    if not matches:
        raise FileNotFoundError(f'Missing Drive folder {name} under {dataset}')
    if len(matches) != 1:
        raise RuntimeError(f'Expected exactly one {name} under {dataset} root; run its extraction notebook first')
    # Cache only IDs returned by Drive, never guessed folder IDs.
    catalog[dataset.lower()][key] = matches[0]
    temporary = DEFAULT_CONFIG.with_suffix('.json.partial')
    temporary.write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(DEFAULT_CONFIG)
    return matches[0]
