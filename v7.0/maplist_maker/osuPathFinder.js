'use strict';

const path = require("path");

async function findOsuPath() {
    const rawRoot = process.env.OSU_PATH || path.resolve(__dirname, "..");
    const rootPath = rawRoot.endsWith(path.sep) ? rawRoot : rawRoot + path.sep;
    const songsPath = process.env.OSU_SONGS_PATH || path.join(rootPath, "Songs");

    return {
        exe: path.join(rootPath, "osu!.exe"),
        root: rootPath,
        songs: songsPath
    };
}

module.exports = findOsuPath;