"""Build the two NHSJS Word submissions from one source file."""
import re, subprocess, pathlib
from nhsjs_bib import BIB

SRC = pathlib.Path('nhsjs_v2.md').read_text()
OUT = pathlib.Path('/mnt/user-data/outputs/nhsjs')
OUT.mkdir(parents=True, exist_ok=True)

TITLE = ("Explainable Machine Learning for Testing Whether Polymer Type Predicts "
         "Microplastic Neuroinflammation - Pipeline Validation and Evidence-Gap Analysis")

AUTHORS = ("**Aryav Das^1^**" + "\n\n" +
           "^1^ Northview High School, Johns Creek, Georgia, United States")

ACK_NAMED = ("## Acknowledgments\n\n"
             "The analysis pipeline, benchmark generator, and all result tables are available "
             "at https://github.com/aryavdas009-ctrl/neuroinflammation-microplastics. Random "
             "seeds are fixed throughout, and the pipeline reproduces every table and figure "
             "in this manuscript in a single execution.")

ACK_BLIND = ("## Acknowledgments\n\n"
             "The analysis pipeline, benchmark generator, and all result tables will be made "
             "available in a public repository on acceptance. Random seeds are fixed "
             "throughout, and the pipeline reproduces every table and figure in this "
             "manuscript in a single execution.")

keys = []
for m in re.finditer(r'\[\[([a-z0-9]+)\]\]', SRC):
    if m.group(1) not in keys:
        keys.append(m.group(1))
missing = [k for k in keys if k not in BIB]
if missing:
    raise SystemExit(f"Missing bibliography entries: {missing}")
unused = [k for k in BIB if k not in keys]
NUM = {k: i + 1 for i, k in enumerate(keys)}
print(f"{len(keys)} references cited; unused entries dropped: {unused}")


def refs():
    return "\n\n".join(f"{NUM[k]}. {BIB[k]}" for k in keys)


def standard(t):
    return re.sub(r'(?:\[\[[a-z0-9]+\]\])+',
                  lambda m: '^' + ','.join(str(NUM[k]) for k in
                                           re.findall(r'\[\[([a-z0-9]+)\]\]', m.group(0))) + '^', t)


def online(t):
    def f(m):
        ks = re.findall(r'\[\[([a-z0-9]+)\]\]', m.group(0))
        return ' ' + '^,^'.join(f"(({BIB[k].rstrip()}))" for k in ks)
    return re.sub(r'(?:\[\[[a-z0-9]+\]\])+', f, t)


def build(anon, cite, fname):
    b = SRC.replace('%%TITLE%%', f'# {TITLE}')
    b = b.replace('%%AUTHORS%%', '' if anon else AUTHORS)
    b = b.replace('%%ACKNOWLEDGMENTS%%', ACK_BLIND if anon else ACK_NAMED)
    b = b.replace('%%REFERENCES%%', refs())
    b = re.sub(r'\n{3,}', '\n\n', cite(b))
    md = pathlib.Path(f'/tmp/{fname}.md'); md.write_text(b)
    out = OUT / f'{fname}.docx'
    subprocess.run(['pandoc', str(md), '-o', str(out), '--reference-doc=ref2.docx',
                    '--from=markdown-implicit_figures+pipe_tables+superscript',
                    '--resource-path=.'], check=True)
    print('wrote', out.name)
    return out


a = build(True, standard, TITLE)
b = build(False, online, TITLE + ' - Online Citation Format')
for f in (a, b):
    subprocess.run(['cp', str(f), '/tmp/chk.docx'], check=True)
    subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', '--outdir', '/tmp',
                    '/tmp/chk.docx'], capture_output=True)
    r = subprocess.run(['pdfinfo', '/tmp/chk.pdf'], capture_output=True, text=True)
    pg = [l for l in r.stdout.split('\n') if l.startswith('Pages')]
    print(f.name[:50], '->', pg[0] if pg else '?')
    subprocess.run(['rm', '-f', '/tmp/chk.pdf'])
