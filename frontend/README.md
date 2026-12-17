# 前端

安心保演示项目的 React、TypeScript 和 Vite 前端。项目总体介绍、环境配置和完整运行步骤见[仓库说明](../README.md)。

## 本地开发

```powershell
npm ci
npm run dev
```

Vite 默认运行在 `http://localhost:5173`，并将 `/api` 请求代理到 `http://127.0.0.1:8001`。可复制 `.env.example` 为 `.env.local`，设置 `VITE_BACKEND_HOST` 和 `VITE_BACKEND_PORT`。

## 检查与构建

```powershell
npm run lint
npm run build
```
