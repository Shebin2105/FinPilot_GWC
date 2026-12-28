"""Render local report fixtures in a disposable Chrome profile, without app backend requests."""
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote
from urllib.request import urlopen

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "publication-audit"
BEFORE = "--before" in sys.argv
SITE = OUT / "baseline-site" if BEFORE else ROOT / "frontend/dist"


class Server(SimpleHTTPRequestHandler):
    def __init__(self, *args):
        super().__init__(*args, directory=str(SITE))

    def do_GET(self):
        if self.path.startswith("/reports/"):
            self.path = "/index.html"
        if self.path.startswith("/api/"):
            self.send_error(404)
            return
        super().do_GET()

    def log_message(self, *args):
        pass


def render(ws, port, name):
    obj = json.loads((OUT / (name+".json")).read_text(encoding="utf8"))
    if BEFORE:
        obj["report"].pop("publication", None)
    prefix = name + ("-before" if BEFORE else "-after")
    counter = 0

    def cmd(method, **params):
        nonlocal counter
        counter += 1
        ws.send(json.dumps(dict(id=counter, method=method, params=params)))
        while True:
            msg = json.loads(ws.recv(timeout=25))
            if msg.get("id") == counter:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]

    def js(expression):
        result = cmd("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(str(result["exceptionDetails"])[:250])
        return result["result"].get("value")

    def visit(path, selector):
        cmd("Page.navigate",url=f"http://127.0.0.1:{port}/reports/"+quote(obj["id"])+path)
        for _ in range(80):
            time.sleep(.12)
            if js(f'!!document.querySelector("{selector}")'):
                break
        else:
            raise RuntimeError(str(js("document.body.innerText"))[:400])
        js("document.fonts.ready.then(()=>true)")
        time.sleep(.4)

    def resize(width):
        cmd("Emulation.setDeviceMetricsOverride",width=width,height=960,deviceScaleFactor=1,mobile=False)

    cmd("Page.enable")
    cmd("Network.enable")
    cmd("Network.setBlockedURLs",urls=["https://*"])
    init = cmd("Page.addScriptToEvaluateOnNewDocument",
               source="localStorage.setItem('finpilot_stored_reports',"+json.dumps(json.dumps([obj]))+");")
    resize(1280)
    visit("/print", ".paper-report")
    cmd("Emulation.setEmulatedMedia",media="print")
    pdf = cmd("Page.printToPDF", displayHeaderFooter=False, printBackground=True,
              preferCSSPageSize=True, generateTaggedPDF=True, generateDocumentOutline=True)
    (OUT / f"{prefix}.pdf").write_bytes(base64.b64decode(pdf["data"]))
    cmd("Emulation.setEmulatedMedia",media="screen")
    visit("", "article.dossier")
    info = []
    for width in (1440, 1280, 768, 390):
        resize(width)
        for mode in ("light","charcoal"):
            js(f"""if(document.querySelector('.dossier').dataset.reading !== '{mode}')
                 document.querySelector('.reading-toggle').click()""")
            time.sleep(.24)
            stats = js("""(()=>{let d=document.querySelector('.dossier');return {
              width:innerWidth,mode:d.dataset.reading,overflow:document.documentElement.scrollWidth-innerWidth,
              broken:[...d.querySelectorAll('a[href^="#"]')].filter(e=>!document.getElementById(e.hash.slice(1))).map(e=>e.hash),
              height:document.documentElement.scrollHeight}})()""")
            info.append(stats)
            if width==1280 and mode=="light":
                (OUT/f"{prefix}.txt").write_text(js("document.querySelector('.dossier').innerText"),encoding="utf8")
            shot = cmd("Page.captureScreenshot", format="jpeg",quality=76,captureBeyondViewport=True,
                       clip=dict(x=0,y=0,width=width,height=min(stats['height'],15900),scale=1))
            (OUT / f"{prefix}-{width}-{mode}.jpg").write_bytes(base64.b64decode(shot["data"]))
    cmd("Page.removeScriptToEvaluateOnNewDocument",identifier=init["identifier"])
    (OUT / f"{prefix}-browser.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(prefix, [(a["width"],a["mode"],a["overflow"],len(a["broken"])) for a in info],flush=True)


def main():
    server = ThreadingHTTPServer(("127.0.0.1",0), Server)
    Thread(target=server.serve_forever,daemon=True).start()
    browser = os.getenv("CHROME_PATH") or shutil.which("google-chrome") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        process = subprocess.Popen([browser,"--headless=new","--disable-gpu","--disable-background-networking",
            "--no-first-run","--disable-extensions","--remote-debugging-port=0","--user-data-dir="+profile,"about:blank"],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            file = Path(profile)/"DevToolsActivePort"
            for _ in range(100):
                if file.exists():
                    break
                time.sleep(.1)
            port = int(file.read_text().splitlines()[0])
            pages=json.loads(urlopen(f"http://127.0.0.1:{port}/json/list",timeout=5).read())
            url = next(p["webSocketDebuggerUrl"] for p in pages if p["type"]=="page")
            with connect(url, max_size=50000000,proxy=None) as ws:
                for name in [a for a in sys.argv[1:] if not a.startswith("--")] or ["RELIANCE.NS","SOFI","AAPL","META"]:
                    render(ws,server.server_port,name)
        finally:
            process.terminate()
            process.wait(timeout=8)
            server.shutdown()


if __name__ == "__main__":
    main()

