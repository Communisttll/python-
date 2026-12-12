"""Serve a disposable test database; drive the actual app through Chromium."""

import os
from pathlib import Path
import subprocess
import sys
from threading import Thread

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_app import ApplicationFlowTests, app, connect
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    node = os.environ.get("COMPASS_NODE")
    if not node:
        raise SystemExit("Set COMPASS_NODE to the installed Node.js executable; NODE_PATH must include playwright.")
    ApplicationFlowTests.setUpClass()
    server = None
    try:
        ApplicationFlowTests().setUp()
        if "--demo" in sys.argv:
            # Only the temporary video server exposes this fixed query on its own test database.
            sql = (ROOT / "database" / "06-demo-queries.sql").read_text(encoding="utf-8")
            query = next(block for block in sql.split("\n\n") if block.startswith("-- 核对同一课题"))
            query = query.split("\n", 1)[1].strip()

            @app.get("/_demo/score-check")
            def score_check():
                with connect(ApplicationFlowTests.database) as db:
                    return {"query": query, "rows": db.execute(query).fetchall()}

        server = make_server("127.0.0.1", 8009, app, threaded=True)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        script = ROOT / "tests" / "check-browser.cjs"
        if "--demo" in sys.argv:
            script = ROOT / "scripts" / "record-demo.cjs"
        elif "--verify" in sys.argv:
            script = ROOT / "tests" / "verify-artifacts.cjs"
        result = subprocess.run([node, str(script)], cwd=ROOT, env={**os.environ, "COMPASS_BASE_URL": "http://127.0.0.1:8009"})
    finally:
        if server:
            server.shutdown()
            server.server_close()
        ApplicationFlowTests.tearDownClass()
    raise SystemExit(result.returncode)
