import { render } from "@solidjs/web";
import { Root } from "./app";
import "./app.css";

const root = document.getElementById("app");
if (root) render(() => <Root />, root);
