"""Per-video object ZIPs; Drive folders match the existing embedding layout."""
from pathlib import Path
import shutil
import zipfile


def video_ids(dataset, start, end):
    maximum = 28450 if dataset.upper() == 'V3C' else 75
    if type(start) is not int or type(end) is not int or not 1 <= start <= end <= maximum:
        raise ValueError('Invalid inclusive video range')
    return [f'{i:05d}' if dataset.upper() == 'V3C' else f'LHE{i:02d}' for i in range(start, end + 1)]


def unpack_objects(archive, data, dataset, video):
    data = Path(data).resolve()
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip():
            raise ValueError('Corrupt object archive')
        for member in bundle.infolist():
            if member.is_dir():
                continue
            parts = member.filename.split('/')
            if '\\' in member.filename or '..' in parts or len(parts) < 3 or parts[0] != video:
                raise ValueError('Object ZIP must contain <video>/objects or <video>/masks')
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Symlinks are not accepted')
            kind = parts[1]
            if kind not in ('objects', 'masks'):
                raise ValueError('Unexpected object artifact')
            target = (data / kind / dataset / video / Path(*parts[2:])).resolve()
            if not target.is_relative_to(data / kind / dataset / video):
                raise ValueError('Unsafe object archive path')
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)


def package_objects(data, dataset, video, output):
    data = Path(data)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED) as bundle:
        manifest = data / 'objects' / dataset / 'manifest.json'
        if manifest.is_file():
            bundle.write(manifest, f'{video}/objects/extraction.meta')
        for kind in ('objects', 'masks'):
            folder = data / kind / dataset / video
            for file in sorted(folder.rglob('*')):
                if file.is_file():
                    bundle.write(file, f'{video}/{kind}/{file.relative_to(folder).as_posix()}')
