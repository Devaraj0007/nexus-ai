/** @type {import('next').NextConfig} */
const backend = process.env.NEXUS_BACKEND ?? "http://127.0.0.1:8000";

const nextConfig = {
  reactStrictMode: true,
  env: {
    NEXT_PUBLIC_BACKEND_URL: backend,
  },
  async rewrites() {
    // Proxy API calls so the browser only ever talks to one origin.
    return [{ source: "/api/:path*", destination: `${backend}/api/:path*` }];
  },
};

module.exports = nextConfig;
