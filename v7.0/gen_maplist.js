#!/usr/bin/env node

'use strict';

const osuPathFinder = require("./maplist_maker/osuPathFinder");
const osuDBGetter = require("./maplist_maker/osuDBGetter");
const express = require('express');
const fs = require('fs');
const path = require('path');

async function main() {
    const osuPaths = await osuPathFinder();

    let osuDB = { beatmaps: [] };
    if (osuPaths.songs && fs.existsSync(osuPaths.songs)) {
        console.log("Starting to parse beatmaps, this may take a while...");
        osuDB = osuDBGetter(osuPaths.songs);
    } else {
        console.warn(`osu! Songs folder not found at "${osuPaths.songs}". Starting with empty beatmap list.`);
    }

    const app = express();
    app.use("/beatmaps", function(req, res) {
        res.set("Content-Type", "application/json");
        res.send(JSON.stringify({
            path: osuPaths.root,
            maps: osuDB.beatmaps
        }));
    });
    app.use(express.json({ limit: '200mb' }));
    app.use("/save", function(req, res) {
        try {
            const contents = (req.body && req.body.contents) || "";
            fs.writeFileSync(path.join(__dirname, "maplist.txt"), contents);
            res.send("saved");
        } catch (e) {
            console.error("Failed to save maplist.txt:", e.message);
            res.send("fail");
        }
    });
    app.use("/", express.static(path.join(__dirname, 'maplist_maker/html')));

    app.use(function(req, res) {
        res.status(404).send("404");
    });

    const port = Number(process.env.PORT) || 3000;
    app.listen(port, '0.0.0.0', function () {
        console.log(`Node server listening on http://0.0.0.0:${port}/`);
        console.log('Application is ready.');
    });
}
main();