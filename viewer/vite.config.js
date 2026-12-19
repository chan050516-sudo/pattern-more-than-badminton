import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const REPO_ROOT = path.resolve(__dirname, "..");
const BUNDLES_DIR = path.join(REPO_ROOT, "outputs", "viewer_bundles");
const BUNDLES_INDEX = path.join(BUNDLES_DIR, "index.json");
const DEFAULT_VIDEO_DIR = path.join(REPO_ROOT, "data", "raw");

function resolveMatchBundleDir(matchKey) {
  if (!fs.existsSync(BUNDLES_INDEX)) return null;
  try {
    const idx = JSON.parse(fs.readFileSync(BUNDLES_INDEX, "utf-8"));
    const entry = (idx.matches || []).find((m) => m.id === matchKey);
    if (!entry) return null;
    const resolved = path.resolve(BUNDLES_DIR, entry.bundle_path);
    if (!resolved.startsWith(REPO_ROOT)) return null;
    return resolved;
  } catch {
    return null;
  }
}

/** Read-only local dev middleware serving multi-match bundles/index.json, per-match shards, and HTTP-Range local MP4s. */
function localBtiDataPlugin() {
  return {
    name: "bti-local-data",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (!req.url) return next();
        const urlPath = decodeURIComponent(req.url.split("?")[0]);

        // 1. Multi-match index manifest
        if (urlPath === "/bundles/index.json") {
          if (!fs.existsSync(BUNDLES_INDEX)) {
            res.statusCode = 404;
            res.end("bundles/index.json not found");
            return;
          }
          res.setHeader("Content-Type", "application/json; charset=utf-8");
          res.setHeader("Cache-Control", "no-store");
          fs.createReadStream(BUNDLES_INDEX).pipe(res);
          return;
        }

        // 2. Per-match bundle files: /bundles/<matchKey>/<relativePath>
        if (urlPath.startsWith("/bundles/")) {
          const rest = urlPath.slice("/bundles/".length);
          const slashIdx = rest.indexOf("/");
          if (slashIdx <= 0) {
            res.statusCode = 400;
            res.end("Invalid bundle path");
            return;
          }
          const matchKey = rest.slice(0, slashIdx);
          const rel = rest.slice(slashIdx + 1);
          const baseDir = resolveMatchBundleDir(matchKey);
          if (!baseDir) {
            res.statusCode = 404;
            res.end("Match bundle not registered");
            return;
          }
          const full = path.resolve(baseDir, rel);
          if (!full.startsWith(baseDir) || !fs.existsSync(full)) {
            res.statusCode = 404;
            res.end("Bundle file not found");
            return;
          }
          res.setHeader("Content-Type", "application/json; charset=utf-8");
          fs.createReadStream(full).pipe(res);
          return;
        }

        // 3. Local MP4 video streaming with HEAD check + HTTP 206 Range support
        if (urlPath.startsWith("/video/")) {
          const rel = urlPath.slice("/video/".length);
          const full = path.resolve(DEFAULT_VIDEO_DIR, rel);
          if (!full.startsWith(DEFAULT_VIDEO_DIR) || !fs.existsSync(full)) {
            res.statusCode = 404;
            res.end("Video not found");
            return;
          }
          const stat = fs.statSync(full);
          if (req.method === "HEAD") {
            res.writeHead(200, {
              "Content-Length": stat.size,
              "Content-Type": "video/mp4",
              "Accept-Ranges": "bytes",
            });
            res.end();
            return;
          }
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
