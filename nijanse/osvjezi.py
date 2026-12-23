#!/usr/bin/env python3
"""Pravi nijanse/katalog.json iz tvorničke prodavnice shop.goldenrose.com.tr.

Stari izvor (www.goldenrose.com.tr/img/product/kind|zoom|middle) ugašen je 02.11.2026. Na novom sajtu svaka nijansa je zaseban
proizvod, ali svaka stranica nosi BARKOD i kataloški broj, a većina galerija ima sliku razmaza boje na bijeloj podlozi. Ova skripta čita
sitemap i stranice proizvoda (robots.txt ih dozvoljava), pronađe tu sliku i zapiše koji dio slike je swatch. Alat i B2B samo čitaju rezultat.

  python3 nijanse/osvjezi.py                puni ili inkrementalni prolaz (čita samo stranice čiji se lastmod promijenio)
  python3 nijanse/osvjezi.py --najvise 5    proba: samo prvih 5 stranica, ništa se ne zapisuje

Zapis proizvoda: b barkod · k kataloški broj · s serija · n nijansa · u adresa stranice · t lastmod · i slike ("ID-KAT") ·
p koja slika je čist proizvod · v=1 slike/<barkod>.jpg postoji · w swatch: h boja, z odakle je (a stara arhiva · r razmaz · m ambalaža · t
tekstura glitera ili palete, uz i,x,y,k = slika i kvadrat u promilima ŠIRINE)
· x=1 proizvoda više nema u prodavnici (zapis i slike ostaju). Slika galerije: SAJT/x-<ID>-<KAT>-<B|O|K>.jpg (800, 533 ili 267 px širine).

Uz katalog se čuvaju i kopije: slike/<barkod>.jpg (proizvod na bijelom kvadratu 1000 px) i sw/<barkod>.jpg (swatch 200 px). Alat i B2B čitaju
njih, a ne fabrički sajt: on odbija proxy, a stari sajt je već jednom ugašen preko noći pa su slike nestale.

Swatch je JEDNA boja, izmjerena sa slike, a ne isječak (isječak je znao uhvatiti logo ili sjenu). Izuzetak su gliteri i palete. Podaci za artikle
kojih u prodavnici nema (x=1) i boje z=a potiču iz stare arhive starog sajta i iz B2B kataloga (uvoz 23.12.2026) i ova skripta ih NE dira.
"""
import argparse, concurrent.futures as cf, datetime, html, io, json, os, re, sys, time, urllib.request
import numpy as np
from PIL import Image, ImageFilter

SAJT = "https://shop.goldenrose.com.tr/"
UA = "goldenrose-ba-katalog/1.0"
OVDJE = os.path.dirname(os.path.abspath(__file__))
IZLAZ = os.path.join(OVDJE, "katalog.json")
RADNIKA = 6
NAJVISE_SLIKA = 8


def uzmi(url):
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
                return r.read()
        except Exception as e:
            greska = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"{url}: {greska}")


# ── boja ────────────────────────────────────────────────────────────────────────────────────────────────────────
def u_lab(rgb):
    c = rgb.astype(float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    x = c @ np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]).T / np.array([.95047, 1, 1.08883])
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def izmjeri(im):
    """Mjere po kojima se razmaz boje razlikuje od slike proizvoda."""
    a = np.asarray(im.convert("RGB"))
    H, W = a.shape[:2]
    rub = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)])
    m = a.min(2) < 243
    o = {"bijelo": float((rub.min(1) >= 247).mean()), "povrsina": float(m.mean()), "m": m, "a": a, "visina": 0., "ab": 99., "dl": 99.}
    if m.sum() < 150:
        return o
    ys = np.where(m)[0]
    L = u_lab(a)
    P = L[m]
    sred = np.median(P, 0)
    o.update(visina=float((np.percentile(ys, 99.5) - np.percentile(ys, .5)) / H), L=L,
             ab=float(np.percentile(np.abs(P[:, 1:] - sred[1:]).max(1), 85)), dl=float(np.percentile(np.abs(P[:, 0] - sred[0]), 85)))
    return o


def je_razmaz(o):
    if o["bijelo"] <= .97 or not .002 < o["povrsina"] < .35 or o["visina"] >= .66:
        return False
    # Trag olovke i kratak potez su niski i mali; svjetlina im zbog tankih rubova jako varira, pa se ne mjeri.
    # Pudrijere, kutije i tube su više, a tuba pored razmaza se odaje velikom razlikom svjetline.
    return o["ab"] < 45 if o["visina"] < .45 and o["povrsina"] < .13 else o["ab"] < 22 and o["dl"] < 34


def je_proizvod(o):
    return o["bijelo"] > .97 and .02 < o["povrsina"] < .7 and o["visina"] > .4 and not je_razmaz(o)


def najveci_kvadrat(m):
    H, W = m.shape
    d = np.zeros((H + 1, W + 1), int)
    naj = (0, 0, 0)
    for y in range(H):
        for x in np.nonzero(m[y])[0]:
            v = min(d[y, x], d[y, x + 1], d[y + 1, x]) + 1
            d[y + 1, x + 1] = v
            if v > naj[2]:
                naj = (int(y - v + 1), int(x - v + 1), int(v))
    return naj


def boja(o):
    """Medijan bez sjena i odsjaja, dalje od ruba razmaza."""
    m = o["m"]
    e = np.asarray(Image.fromarray((m * 255).astype("uint8")).filter(ImageFilter.MinFilter(5))) > 0
    e = e if e.sum() >= 120 else m
    P, R = o["L"][e], o["a"][e]
    lo, hi = np.percentile(P[:, 0], [15, 75])
    return "#%02x%02x%02x" % tuple(int(v) for v in np.median(R[(P[:, 0] >= lo) & (P[:, 0] <= hi)], 0))


def odaberi(mjere):
    """[izmjeri(...)] → (indeks slike proizvoda, swatch | None)."""
    proizvod = next((i for i, o in enumerate(mjere) if o and je_proizvod(o)), 0)
    kand = [(o["ab"], i) for i, o in enumerate(mjere) if o and je_razmaz(o)]
    if not kand:
        return proizvod, None
    i = min(kand)[1]
    o = mjere[i]
    y, x, k = najveci_kvadrat(o["m"])
    W = o["a"].shape[1]
    ruza = round(k * .06)                                           # malo unutra: rub razmaza je izglađen prema bijelom
    x, y, k = x + ruza, y + ruza, k - 2 * ruza
    w = {"i": i, "x": round(x / W * 1000), "y": round(y / W * 1000), "k": round(k / W * 1000), "h": boja(o)}
    if o["visina"] > .4 and o["povrsina"] > .13:                    # visoko i veliko: možda je bočica, a ne razmaz
        w["d"] = 1
    return proizvod, w


# ── kopije slika ────────────────────────────────────────────────────────────────────────────────────────────────
def kvadrat(im, z=1000):
    """Obreže bjelinu i centrira proizvod na bijeli kvadrat."""
    im = im.convert("RGB")
    m = np.asarray(im).min(2) < 243
    if m.sum() > 150:
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
        im = im.crop((int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1))
    f = z * .92 / max(im.size)
    im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.LANCZOS)
    c = Image.new("RGB", (z, z), "white")
    c.paste(im, ((z - im.width) // 2, (z - im.height) // 2))
    return c


def swatch(im, w, z=200):
    """Puna boja; isječak teksture samo za glitere i palete."""
    if w.get("z") != "t":
        return Image.new("RGB", (z, z), w["h"])
    g = im.width / 1000
    return im.convert("RGB").crop(tuple(round(v * g) for v in (w["x"], w["y"], w["x"] + w["k"], w["y"] + w["k"]))).resize((z, z), Image.LANCZOS)


def sacuvaj(r, star=None):
    """Zapiše kopije za jedan proizvod; preskače ako se izbor nije promijenio, a fajl postoji."""
    if not re.fullmatch(r"\d{8,14}", r["b"]) or not r["i"]:
        return
    otvori = lambda sid: Image.open(io.BytesIO(uzmi(f"{SAJT}x-{sid}-B.jpg")))
    p, isto = os.path.join(OVDJE, "slike", r["b"] + ".jpg"), bool(star)
    if not r.get("bez") and not (os.path.exists(p) and isto and (not star["i"] or star["i"][star["p"]] == r["i"][r["p"]])):
        kvadrat(otvori(r["i"][r["p"]])).save(p, quality=82, optimize=True)
    w, p = r.get("w"), os.path.join(OVDJE, "sw", r["b"] + ".jpg")
    if w and not (isto and star.get("w") == w and os.path.exists(p)):
        swatch(otvori(r["i"][w["i"]]) if w.get("z") == "t" else None, w).save(p, quality=92, optimize=True)


# ── stranica ────────────────────────────────────────────────────────────────────────────────────────────────────
def procitaj_stranicu(h):
    p = {}
    for m in re.findall(r"<script[^>]*ld\+json[^>]*>(.*?)</script>", h, re.S):
        try:
            d = json.loads(m)
        except ValueError:
            continue
        for g in d.get("@graph") or [d]:
            if g.get("@type") == "Product":
                p = g
    b = re.search(r'id="product-barcode-code" value="([^"]*)"', h)
    k = re.search(r'id="supplier-product-code"[^>]*>([^<]*)', h)
    n = re.search(r'id="sub-one-select"[^>]*>([^<]*)', h)
    s = re.search(r'\\"model\\":\\"(.*?)\\"', h)
    slike = p.get("image") or []
    slike = [slike] if isinstance(slike, str) else slike
    ids = [m.group(1) for m in (re.search(r"-(\d+-\d+)-[A-Z]\.jpg$", u) for u in slike) if m]
    return {"b": (b.group(1) if b else p.get("gtin13") or "").strip(), "k": k.group(1).strip() if k else "",
            "s": html.unescape(s.group(1).replace("\\/", "/")).strip() if s else "", "n": html.unescape(n.group(1)).strip() if n else "",
            "a": html.unescape(p.get("name") or "").strip(), "i": list(dict.fromkeys(ids))[:NAJVISE_SLIKA]}


def slika(sid, velicina="O"):
    try:
        return izmjeri(Image.open(io.BytesIO(uzmi(f"{SAJT}x-{sid}-{velicina}.jpg"))))
    except Exception:
        return None


def obradi(url, lastmod, star=None, zapisi=True):
    r = procitaj_stranicu(uzmi(SAJT + url).decode("utf8", "replace"))
    if star and star.get("i") == r["i"]:                            # iste slike → raniji izbor ostaje
        r.update({k: star[k] for k in ("p", "w") if k in star})
    else:
        mjere = [slika(s) for s in r["i"]]
        r["p"], w = odaberi(mjere) if mjere else (0, None)
        if w and w["i"] == r["p"]:                                  # galerija ima samo razmaz: to nije slika proizvoda
            r["bez"] = 1
        if star and "w" in star and (star["w"]["z"] == "a" or not w):   # arhiva i ranije izmjerena boja ostaju
            w = star["w"]
        elif w:
            w = {**w, "z": "t"} if re.search("Glitter|Palette", r["s"]) else {"h": w["h"], "z": "r"}
        if w and r["n"]:                                            # bez nijanse (četkice, setovi) swatch nema smisla
            r["w"] = w
    r.update(u=url, t=lastmod)
    if zapisi:
        sacuvaj(r, star)
        r.pop("bez", None)
        if os.path.exists(os.path.join(OVDJE, "slike", r["b"] + ".jpg")):
            r["v"] = 1
    return r


def sitemap():
    x = uzmi(SAJT + "xml/sitemap/product.xml").decode("utf8")
    return [(u.replace(SAJT, ""), t[:19]) for u, t in re.findall(r"<loc>([^<]+)</loc>.*?<lastmod>([^<]+)</lastmod>", x, re.S)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--najvise", type=int)
    a = ap.parse_args()
    staro = {}
    if os.path.exists(IZLAZ):
        staro = {r["u"]: r for r in json.load(open(IZLAZ, encoding="utf8"))["p"]}
    mapa = sitemap()
    if len(mapa) < 500 or len(mapa) < .8 * len(staro):
        sys.exit(f"sitemap ima samo {len(mapa)} proizvoda (ranije {len(staro)}); katalog nije dirnut")
    posao = [(u, t) for u, t in mapa if staro.get(u, {}).get("t") != t]
    if a.najvise:
        posao = mapa[:a.najvise]
    novo, greske = {u: staro[u] for u, _ in mapa if u in staro}, []
    for d in ("slike", "sw"):
        os.makedirs(os.path.join(OVDJE, d), exist_ok=True)
    with cf.ThreadPoolExecutor(RADNIKA) as ex:
        f = {ex.submit(obradi, u, t, staro.get(u), not a.najvise): u for u, t in posao}
        for g in cf.as_completed(f):
            try:
                novo[f[g]] = g.result()
            except Exception as e:
                greske.append(f"{f[g]}: {e}")
    red = [{k: v for k, v in novo[u].items() if k != "x"} for u, _ in mapa if u in novo and novo[u]["b"]]
    ima = {r["b"] for r in red}
    red += [{**r, "x": 1} for r in staro.values() if r["b"] not in ima]
    print(f"{len(mapa)} proizvoda · obrađeno {len(posao)} · grešaka {len(greske)} · sa swatchom {sum('w' in r for r in red)}")
    print("\n".join(greske[:10]))
    if a.najvise:
        print(json.dumps([novo[u] for u, _ in posao if u in novo], ensure_ascii=False, indent=1))
        sys.exit(1 if greske else 0)
    if len(greske) > .1 * max(20, len(posao)):
        sys.exit("previše grešaka; katalog nije dirnut")
    if red == list(staro.values()):
        return print("bez promjena")
    with open(IZLAZ, "w", encoding="utf8") as d:
        d.write('{"kad":"%s","p":[\n' % datetime.date.today().isoformat())
        d.write(",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in red) + "\n]}\n")


if __name__ == "__main__":
    main()
