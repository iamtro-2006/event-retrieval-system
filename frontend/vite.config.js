import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const proxyTarget = process.env.VITE_PROXY_TARGET;

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "0.0.0.0",     // Lắng nghe trên toàn bộ giao diện mạng
    port: 5173,          // Cố định port 5173
    strictPort: true,    // Không tự động đổi port

    // Nếu "all" chạy tốt thì giữ nguyên, nếu lỗi hãy đổi thành mảng dưới đây:
    allowedHosts: proxyTarget
      ? true
      : [
          "app.tku.life",
          ".tku.life",       // Cho phép tất cả subdomain của tku.life nếu cần
        ],
    ...(proxyTarget
      ? {
          proxy: Object.fromEntries(
            ["/api", "/health", "/keyframes", "/videos", "/mapkeyframes", "/masks"].map(
              (prefix) => [prefix, { target: proxyTarget, changeOrigin: false }]
            )
          ),
        }
      : {}),
  },
});