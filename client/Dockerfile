FROM node:22-alpine AS build
WORKDIR /client
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM build AS runtime-deps
RUN npm prune --omit=dev

FROM node:22-alpine
WORKDIR /client
ENV NODE_ENV=production HOST=0.0.0.0 API_TARGET=http://api:8000
COPY --from=runtime-deps /client/node_modules ./node_modules
COPY --from=build /client/dist ./dist
COPY package.json server.js ./
USER node
EXPOSE 8080
CMD ["node", "server.js"]
