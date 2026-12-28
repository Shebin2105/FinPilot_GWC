"""Opt-in Chromium test of the built application against loopback FastAPI and disposable SQL."""

import base64
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from zipfile import ZipFile

import httpx
import pytest
import uvicorn
from app.main import create_app
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .test_finance import QUESTION

ROOT = Path(__file__).resolve().parents[3]
DIST = ROOT / "frontend" / "dist"
CHROME = os.getenv("FINPILOT_TEST_CHROME")
pytestmark = pytest.mark.skipif(
    not CHROME, reason="Set FINPILOT_TEST_CHROME to opt in after building the frontend"
)


class Browser:
    def __init__(self, ws):
        self.ws = ws
        self.seq = 0
        self.errors = []

    def send(self, method, **values):
        self.seq += 1
        self.ws.send(json.dumps({"id": self.seq, "method": method, "params": values}))
        while True:
            msg = json.loads(self.ws.recv(timeout=20))
            if msg.get("method") == "Runtime.exceptionThrown":
                self.errors.append(msg["params"]["exceptionDetails"]["text"])
            if msg.get("id") == self.seq:
                assert "error" not in msg, msg
                return msg["result"]

    def js(self, expression):
        result = self.send(
            "Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True
        )
        assert "exceptionDetails" not in result, result
        return result["result"].get("value")

    def until(self, expression, timeout=20):
        stop = time.monotonic() + timeout
        while time.monotonic() < stop:
            if self.js("Boolean(" + expression + ")"):
                return
            time.sleep(0.16)
        raise AssertionError((expression, self.js("document.body.innerText.slice(-900)"), self.errors))

    def click(self, selector):
        self.js("document.querySelector(" + json.dumps(selector) + ").click()")

    def press(self, key, code):
        event = dict(key=key, code=key, windowsVirtualKeyCode=code)
        if key == "Enter":
            # Chrome activates native buttons on the carriage-return keypress.
            self.send("Input.dispatchKeyEvent", type="keyDown", text="\r", **event)
        else:
            self.send("Input.dispatchKeyEvent", type="rawKeyDown", **event)
        self.send("Input.dispatchKeyEvent", type="keyUp", **event)

    def check_contrast(self):
        # Use the browser's own color conversion for theme variables and color-mix.
        # Sample flat text surfaces only. This does not audit the entire application.
        ratios = self.js("""(()=>{
          const ctx=document.createElement('canvas').getContext('2d',{willReadFrequently:true})
          const luma=()=>{
            const values=[...ctx.getImageData(0,0,1,1).data].slice(0,3).map(x=>x/255)
              .map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4)
            return .2126*values[0]+.7152*values[1]+.0722*values[2]
          }
          const paint=color=>{ctx.fillStyle=color;ctx.fillRect(0,0,1,1)}
          const targets=['.rv-point.lead','.rv-byline','.rv-mast .rv-primary',
            '.rv-refs button','.rv-question span','.rv-bottom>small']
          return Object.fromEntries(targets.map(selector=>{
            const el=document.querySelector(selector),chain=[]
            for(let n=el;n;n=n.parentElement)chain.unshift(n)
            paint('white')
            chain.forEach(n=>paint(getComputedStyle(n).backgroundColor))
            const a=luma()
            paint(getComputedStyle(el).color)
            const b=luma()
            return [selector,(Math.max(a,b)+.05)/(Math.min(a,b)+.05)]
          }))
        })()""")
        print("Minimum contrast", round(min(ratios.values()), 2))
        assert min(ratios.values()) >= 4.5, ratios

    def screen(self, name, width, height):
        self.send(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=1,
            mobile=width < 800,
        )
        time.sleep(0.4)
        assert self.js("document.documentElement.scrollWidth <= innerWidth")
        target = os.getenv("FINPILOT_VAULT_SCREENSHOTS")
        if target:
            png = self.send("Page.captureScreenshot", format="png")
            (Path(target) / (name + ".png")).write_bytes(base64.b64decode(png["data"]))

    def question(self, text):
        self.js(
            """(()=>{const el=document.querySelector('.rv-compose textarea')
          Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(el,"""
            + json.dumps(text)
            + """)
          el.dispatchEvent(new Event('input',{bubbles:true}));el.focus()})()"""
        )
        self.until("!document.querySelector('.rv-send').disabled")
        self.send(
            "Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13
        )
        self.send(
            "Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter", windowsVirtualKeyCode=13
        )


@pytest.fixture
def browser(cloud, tmp_path):
    from websockets.sync.client import connect

    assert (DIST / "index.html").is_file()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = "http://127.0.0.1:" + str(sock.getsockname()[1])
        cloud.config = cloud.config.model_copy(update={"frontend_url": origin})
        assert not cloud.config.vault_external_processing
        app = create_app(private_store=cloud, vault=cloud.config)
        app.mount("/assets", StaticFiles(directory=DIST / "assets"))
        app.mount("/fonts", StaticFiles(directory=DIST / "fonts"))

        @app.get("/vault")
        def page():
            return FileResponse(
                DIST / "index.html",
                headers={
                    "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"
                },
            )

        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False, ws="none"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        chrome = None
        profile = tmp_path / "browser"
        try:
            for _ in range(150):
                if server.started:
                    break
                time.sleep(0.1)
            assert server.started
            # Establish an ordinary session using the synthetic Google transport.
            with httpx.Client(base_url=origin, trust_env=False) as auth:
                assert auth.get("/api/v1/auth/google").status_code == 303
                assert auth.get("/api/v1/auth/callback?code=owner").status_code == 303
                cookie = auth.cookies["fp_session"]
            chrome = subprocess.Popen(
                [
                    CHROME,
                    "--headless=new",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-networking",
                    "--disable-sync",
                    "--disable-extensions",
                    "--disable-gpu",
                    "--remote-debugging-port=0",
                    "--user-data-dir=" + str(profile),
                    "about:blank",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            port = profile / "DevToolsActivePort"
            for _ in range(120):
                if port.exists() or chrome.poll() is not None:
                    break
                time.sleep(0.1)
            assert port.exists(), "Chrome did not start"
            with httpx.Client(trust_env=False) as http:
                tabs = http.get(
                    "http://127.0.0.1:" + port.read_text().splitlines()[0] + "/json/list"
                ).json()
            target = next(tab["webSocketDebuggerUrl"] for tab in tabs if tab["type"] == "page")
            with connect(target, proxy=None, max_size=8 * 1024 * 1024) as ws:
                b = Browser(ws)
                b.send("Runtime.enable")
                b.send("Network.enable")
                b.send("Network.setCookie", name="fp_session", value=cookie, url=origin, httpOnly=True)
                b.send("Page.navigate", url=origin + "/vault")
                b.until("document.querySelector('.rv-drop')")
                yield b
                assert not b.errors
        finally:
            if chrome is not None:
                chrome.terminate()
                chrome.wait(timeout=10)
            server.should_exit = True
            thread.join(timeout=8)


def test_built_vault_document_to_answer_and_history(browser):
    b = browser
    b.screen("empty", 1440, 900)
    assert "Local analysis ?" not in b.js("document.body.innerText")
    with ZipFile(ROOT / "FinPilot-Research-Vault-Prototype-Tests.zip") as archive:
        sample = archive.read("FinPilot-Research-Vault/samples/annual.pdf")
    pdf = base64.b64encode(sample).decode()
    upload = (
        """(()=>{const d=new DataTransfer()
       const bytes=Uint8Array.from(atob('"""
        + pdf
        + """'),c=>c.charCodeAt(0))
       d.items.add(new File([bytes],'Annual report.pdf',{type:'application/pdf'}))
       document.querySelector('.rv-drop').dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer:d}))})()"""
    )
    b.js(upload)
    b.until("document.querySelector('.rv-file')")
    b.send("Page.reload", ignoreCache=True)
    time.sleep(0.5)
    b.until("document.querySelector('.rv-file input:enabled')", 48)
    assert not b.js("document.querySelector('.rv-file input').checked")
    b.js(upload)
    b.until("document.body.innerText.includes('Already in your library')")
    b.click(".rv-file input")
    b.js(
        "let d=document.querySelector('select');d.value='deep';d.dispatchEvent(new Event('change',{bubbles:true}))"
    )
    b.question(QUESTION)
    b.until("document.querySelector('.rv-table')")
    assert b.js("document.querySelector('.rv-turn').innerText.includes('25.00%')")
    b.screen("analysis", 1440, 900)
    b.check_contrast()
    b.screen("laptop", 1280, 720)
    b.click(".rv-methods summary")
    assert b.js("document.querySelector('.rv-methods').innerText.includes('INR')")
    b.click(".rv-methods summary")
    b.js("document.querySelector('.rv-refs button').focus()")
    assert b.js("!!document.activeElement.closest('.rv-refs')")
    b.press("Enter", 13)
    b.until("document.querySelector('dialog[open]')", 4)
    b.until("document.querySelector('mark')")
    b.until("document.activeElement.closest('dialog')")
    b.press("Tab", 9)
    assert b.js("!!document.activeElement.closest('dialog')")
    first = b.js("document.querySelector('mark').textContent")
    b.click("[aria-label='Next source']")
    b.until(
        "document.querySelector('mark')?.textContent && document.querySelector('mark').textContent!=="
        + json.dumps(first)
    )
    b.screen("source", 1440, 900)
    b.press("Escape", 27)
    b.until("document.activeElement.closest('.rv-refs')")
    assert b.js("getComputedStyle(document.activeElement).outlineStyle !== 'none'")
    # Lose the acceptance response after the server started the follow-up. Recovery
    # must use the same receipt and never issue a second analysis.
    b.js("""window.savedFetch=window.fetch
        window.receipts=[]
        window.fetch=async (url,options)=>{
          const response=await window.savedFetch(url,options)
          if(String(url).endsWith('/questions') && options.method==='POST'){
            window.receipts.push([options.headers.get('Idempotency-Key'),response.status])
            if(window.receipts.length===1)throw new TypeError('Connection interrupted')
          }
          return response
        };true""")
    b.question("What about cash?")
    b.until("document.querySelector('.rv-error button')?.textContent==='Recover request'")
    b.click(".rv-error button")
    b.until("document.querySelectorAll('.rv-byline').length===2")
    receipts = b.js("window.receipts")
    assert receipts[0][0] and receipts == [[receipts[0][0], 202], [receipts[0][0], 200]]
    b.until("document.querySelector('.rv-reading').scrollTop>0")
    b.send("Page.reload", ignoreCache=True)
    time.sleep(0.5)
    b.until("document.querySelectorAll('.rv-byline').length===2 && document.readyState==='complete'")
    b.until("document.querySelector('.rv-reading').scrollTop>0")
    b.js("document.documentElement.dataset.theme='dark'")
    b.screen("mobile", 390, 844)
    b.check_contrast()
    assert b.js("""(()=>{const table=document.querySelector('.rv-table')
        table.scrollLeft=130
        return table.scrollLeft>0 && table.scrollWidth>table.clientWidth &&
          table.getBoundingClientRect().right<=innerWidth})()""")
    assert b.js("""document.querySelector('.rv-turn:last-of-type .lead').getBoundingClientRect().top
        < document.querySelector('.rv-bottom').getBoundingClientRect().top""")
    b.click(".rv-turn:last-of-type .rv-refs button")
    b.until("document.querySelector('mark')")
    b.screen("mobile-source", 360, 740)
    b.click("[aria-label='Close panel']")
    b.click(".rv-mobile-library")
    b.until("document.querySelector('dialog[open] .rv-file')")
    b.screen("mobile-shelf", 390, 844)
    b.click("dialog[open] .rv-file input")
    b.click("dialog[open] .rv-primary")
    b.until("!document.querySelector('.rv-turn')")
    b.click(".rv-mast .rv-neutral")
    b.until("document.querySelector('.rv-history button')")
    b.click(".rv-history button")
    b.until("document.querySelectorAll('.rv-turn').length===2")
    assert b.js("document.querySelectorAll('.rv-file.selected').length===1")
    b.screen("narrow", 320, 680)
    assert b.js("""Math.abs(document.querySelector('.rv-options select').getBoundingClientRect().top -
        document.querySelector('.rv-send').getBoundingClientRect().top)<8""")
    # Deliver the old citation after the next one has loaded, ignoring browser cancellation.
    b.js("""window.originalFetch=window.fetch
        window.fetch=async (url,options)=>{
          if(!String(url).includes('/citations/')||window.releaseFirst)return window.originalFetch(url,options)
          const result=await window.originalFetch(url,{...options,signal:undefined})
          await new Promise(resolve=>{window.releaseFirst=resolve})
          return result
        };true""")
    b.click(".rv-refs button")
    b.until("window.releaseFirst")
    b.click("[aria-label='Next source']")
    b.until("document.querySelector('mark')")
    second = b.js("document.querySelector('mark').textContent")
    assert second != first
    b.js("window.releaseFirst(); window.fetch=window.originalFetch;true")
    time.sleep(0.4)
    assert b.js("document.querySelector('mark').textContent") == second
    b.click("[aria-label='Close panel']")
    b.click(".rv-mobile-library")
    b.until("document.querySelector('dialog[open] .rv-file')")
    b.click("dialog[open] .rv-filters button:last-child")
    b.until("!document.querySelector('dialog[open] .rv-file')")
    b.click("dialog[open] .rv-filters button:first-child")
    b.click("dialog[open] .rv-primary")
    b.js("window.confirm=()=>true; true")
    b.click(".rv-mast .rv-neutral")
    b.until("document.querySelector('.rv-history .rv-delete')")
    b.click(".rv-history .rv-delete")
    b.until("!document.querySelector('.rv-history .rv-delete') && !document.querySelector('.rv-turn')")
    b.click("[aria-label='Close panel']")
    assert b.js("!!document.querySelector('.rv-file')")
    # Reopen a question and make the transport return the wrong generation from
    # the same document. The stale answer must close instead of showing a preview.
    assert b.js("!document.querySelector('.rv-file input').checked")
    b.click(".rv-mobile-library")
    b.until("document.querySelector('dialog[open] .rv-file input:enabled')")
    b.click("dialog[open] .rv-file input")
    b.click("dialog[open] .rv-primary")
    b.question(QUESTION)
    b.until("document.querySelector('.rv-refs button')")
    b.js("""window.fetch=async (url,options)=>{
          const res=await window.originalFetch(url,options)
          if(!String(url).includes('/citations/'))return res
          return Response.json({...await res.json(),generation:'retired',excerpt:'stale marker'})
        };true""")
    b.click(".rv-refs button")
    b.until("document.querySelector('.rv-error') && !document.querySelector('.rv-turn,dialog[open]')")
    assert b.js("!document.body.innerText.includes('stale marker')")
    b.js("window.fetch=window.originalFetch;true")
    b.click(".rv-error button")
    b.until("document.querySelector('.rv-file')")
    b.click(".rv-mobile-library")
    b.until("document.querySelector('dialog[open] .rv-file .rv-delete')")
    b.click("dialog[open] .rv-file .rv-delete")
    b.until("!document.querySelector('.rv-file')")
    b.send("Page.reload", ignoreCache=True)
    time.sleep(0.5)
    b.until("document.querySelector('.rv-welcome')")
    assert b.js("!document.querySelector('.rv-file, .rv-turn')")
    b.click(".rv-mobile-library")
    b.until("document.querySelector('dialog[open] .rv-drop')")
    long_name = "quarterly-" + "x" * 150 + ".pdf"
    b.js(upload.replace("Annual report.pdf", long_name).replace("'.rv-drop'", "'dialog[open] .rv-drop'"))
    b.until("document.querySelector('dialog[open] .rv-file input:enabled')", 48)
    b.screen("long-filename", 320, 680)
    assert b.js("""(()=>{const sheet=document.querySelector('dialog[open]')
        const label=sheet.querySelector('.rv-file strong')
        return label.textContent.length>150 && sheet.scrollWidth<=sheet.clientWidth &&
          label.getBoundingClientRect().right<=innerWidth})()""")
    b.js("window.confirm=()=>true;true")
    b.click("dialog[open] .rv-delete")
    b.until("!document.querySelector('.rv-file')")
