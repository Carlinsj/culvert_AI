// Reuse the exact deployable handler from the Python research server.
import { Readable } from "node:stream";
import handler from "../api/route209.js";
let input="";for await(const part of process.stdin)input+=part;
const data=JSON.parse(input),request=Readable.from(data.body?[JSON.stringify(data.body)]:[]);
request.method=data.method;request.url=data.url;request.headers=data.headers||{};
let status=200;const headers={};
await handler(request,{set statusCode(value){status=value;},get statusCode(){return status;},setHeader(key,value){headers[key]=value;},end(body){process.stdout.write(JSON.stringify({status,headers,body:JSON.parse(body)}));}});
