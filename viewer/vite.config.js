import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const REPO_ROOT = path.resolve(__dirname, "..");
const DEFAULT_BUNDLE = path.join(REPO_ROOT, "outputs", "phase3_match28", "viewer_bundle");
const DEFAULT_VIDEO_DIR = path.join(REPO_ROOT, "data", "raw");

/** Lightweight dev middleware to stream local MP4 (with HTTP Range support) & viewer_bundle JSON shards without copying giant videos. */
function localBtiDataPlugin() {
  return {
    name: "bti-local-data",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (!req.url) return next();
        const urlPath = decodeURIComponent(req.url.split("?")[0]);
        if (urlPath.startsWith("/bundle/")) {
          const rel = urlPath.slice("/bundle/".length);
          const full = path.resolve(DEFAULT_BUNDLE, rel);
          if (!full.startsWith(DEFAULT_BUNDLE) || !fs.existsSync(full)) {
            res.statusCode = 404;
            res.end("Bundle file not found");
            return;
          }
          res.setHeader("Content-Type", "application/json; charset=utf-8");
          fs.createReadStream(full).pipe(res);
          return;
        }
        if (urlPath.startsWith("/video/")) {
          const rel = urlPath.slice("/video/".length);
          const full = path.resolve(DEFAULT_VIDEO_DIR, rel);
          if (!full.startsWith(DEFAULT_VIDEO_DIR) || !fs.existsSync(full)) {
            res.statusCode = 404;
            res.end("Video not found");
            return;
          }
          const stat = fs.statSync(full);
          const range = req.headers.range;
          if (range) {
            const m = range.match(/bytes=(\d+)-(\d*)/);
            const start = m ? parseInt(m[1], 10) : 0;
            const end = m && m[2] ? parseInt(m[2], 10) : Math.min(start + 4 * 1024 * 1024, stat.size - 1);
            res.writeHead(206, {
              "Content-Range": `bytes ${start}-${end}/${stat.size}`,
              "Accept-Ranges": "bytes",
              "Content-Length": end - start + 1,
              "Content-Type": "video/mp4",
            });
            fs.createReadStream(full, { start, end }).pipe(res);
          } else {
            res.writeHead(200, {
              "Content-Length": stat.size,
              "Content-Type": "video/mp4",
              "Accept-Ranges": "bytes",
            });
            fs.createReadStream(full).pipe(res);
          }
          return;
        }
        next();
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), localBtiDataPlugin()],
  server: { port: 5173 },
});
