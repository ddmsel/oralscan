import zipfile, io, json, os
from PIL import Image
z = zipfile.ZipFile(os.path.expanduser('~/mnt/Downloads/Bite2Text.zip')); out = {}
for i in z.infolist():
    if '/intraoral-photo/' not in i.filename or i.is_dir(): continue
    try:
        im = Image.open(io.BytesIO(z.read(i))); e = im.getexif(); sub = e.get_ifd(0x8769) if len(e) else {}
        out[i.filename] = dict(model=str(e.get(272, '')), sw=str(e.get(305, '')), dt=str(e.get(306, '')), dto=str(sub.get(36867, '')), sub=str(sub.get(37521, '')), orient=e.get(274), w=im.size[0], h=im.size[1])
    except Exception as ex: out[i.filename] = dict(err=repr(ex)[:80])
json.dump(out, open('study/v15_scans/exif.json', 'w'), indent=0); print(len(out))
