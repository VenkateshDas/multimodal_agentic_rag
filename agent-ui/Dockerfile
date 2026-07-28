# node 22, not 20: @assistant-ui/core pulls nanoid@6, whose `engines` field
# requires ^22 || ^24 || >=26. npm only warns, but running a package outside
# its declared engine range is not a thing to discover in production.
FROM node:22-slim AS builder
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# NEXT_PUBLIC_* is inlined at build time, and this URL is fetched by the
# *browser* -- a compose-internal hostname here produces requests the user's
# machine cannot resolve.
ARG NEXT_PUBLIC_AGENTOS_URL=http://localhost:7777
ENV NEXT_PUBLIC_AGENTOS_URL=$NEXT_PUBLIC_AGENTOS_URL
RUN npm run build

FROM node:22-slim
WORKDIR /app
ENV NODE_ENV=production
COPY --from=builder /app/.next ./.next
COPY --from=builder /app/node_modules ./node_modules
COPY --from=builder /app/package.json ./package.json
COPY --from=builder /app/next.config.* ./

EXPOSE 3000
CMD ["npm", "start"]
