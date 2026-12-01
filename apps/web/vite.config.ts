import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { closeSync, constants, fstatSync, openSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

// Keep the API capability inside the trusted local dev server. It is injected
// only on loopback proxy requests and is never delivered to browser JavaScript.
const dataDir = process.env.SOVEREIGN_DATA_DIR ?? join(homedir(), ".local", "share", "sovereignai");
const credentialPath = join(dataDir, "auth", "api-token");
let localAuthorization = "";
try {
  const descriptor = openSync(credentialPath, constants.O_RDONLY | constants.O_NOFOLLOW);
  try {
    const metadata = fstatSync(descriptor);
    const token = readFileSync(descriptor, "utf8").trim();
    if (
      metadata.isFile() &&
      metadata.uid === process.getuid?.() &&
      (metadata.mode & 0o077) === 0 &&
      token.length >= 40 &&
      token.length <= 128
    ) {
      localAuthorization = `Bearer ${token}`;
    }
  } finally {
    closeSync(descriptor);
  }
} catch {
  // API may not have initialized its private credential yet; the user can reload.
}

const localProxy = {
  target: "http://127.0.0.1:8000",
  configure(proxy: { on(event: string, callback: (proxyRequest: { setHeader(name: string, value: string): void }) => void): void }) {
    proxy.on("proxyReq", (proxyRequest) => {
      if (localAuthorization) proxyRequest.setHeader("Authorization", localAuthorization);
    });
  },
};

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    strictPort: true,
    proxy: {
      "/api": localProxy,
      "/health": localProxy,
    },
  },
  preview: { host: "127.0.0.1", strictPort: true },
});
