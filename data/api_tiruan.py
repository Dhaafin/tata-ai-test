"""API tiruan: python api_tiruan.py  lalu POST http://127.0.0.1:8099/hasil
Header Idempotency-Key wajib. Body JSON: {"kode":..,"status":..,"capaian":..,"sumber":[..]}"""
import json, random
from http.server import BaseHTTPRequestHandler, HTTPServer
SIMPAN = {}
class H(BaseHTTPRequestHandler):
    def _kirim(self, kode, isi):
        self.send_response(kode); self.send_header("Content-Type","application/json"); self.end_headers()
        self.wfile.write(json.dumps(isi).encode())
    def do_GET(self): self._kirim(200, list(SIMPAN.values()))
    def do_POST(self):
        kunci = self.headers.get("Idempotency-Key")
        if self.path != "/hasil" or not kunci: return self._kirim(400, {"galat":"path atau Idempotency-Key salah"})
        if kunci in SIMPAN: return self._kirim(200, SIMPAN[kunci])
        try:
            isi = json.loads(self.rfile.read(int(self.headers.get("Content-Length",0))))
            assert {"kode","status","capaian","sumber"} <= set(isi)
        except Exception: return self._kirim(422, {"galat":"body tidak lengkap"})
        if random.random() < 0.3: return self._kirim(503, {"galat":"sibuk, coba lagi"})
        SIMPAN[kunci] = isi; self._kirim(201, isi)
HTTPServer(("127.0.0.1",8099),H).serve_forever()
