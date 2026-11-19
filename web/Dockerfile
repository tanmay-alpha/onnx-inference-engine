# Crucible web app (TanStack Start, server-side rendered) as a Node server.
#
# The app renders on the server, so it needs a Node runtime: the build has no
# index.html for a static file server. Nitro's node-server preset writes a
# self-contained server to .output/.
#
# VITE_API_URL is inlined into the client bundle at build time:
#   docker build --build-arg VITE_API_URL=https://api.example.com -t crucible-web web/

FROM node:22-alpine AS build
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY . .
ARG VITE_API_URL=http://localhost:8000
ENV VITE_API_URL=$VITE_API_URL \
    NITRO_PRESET=node-server
RUN npm run build

FROM node:22-alpine AS runtime
WORKDIR /app
ENV NODE_ENV=production \
    HOST=0.0.0.0 \
    PORT=3000
COPY --from=build /app/.output ./.output
USER node
EXPOSE 3000
CMD ["node", ".output/server/index.mjs"]
