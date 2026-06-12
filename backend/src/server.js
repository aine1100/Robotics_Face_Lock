const mqtt = require('mqtt');
const WebSocket = require('ws');
const http = require('http');
const fs = require('fs');
const path = require('path');

// Configuration
// Connect to local Mosquitto broker running on this machine
const MQTT_BROKER = 'mqtt://localhost';
const TEAM_ID = 'dragonfly';
const MQTT_TOPIC_VS = `vision/${TEAM_ID}/movement`;
const MQTT_TOPIC_HB = `vision/${TEAM_ID}/heartbeat`;
const MQTT_TOPIC_PREVIEW = `vision/${TEAM_ID}/preview`;
const WS_PORT = 9002;
const HTTP_PORT = 8080; // Port for Dashboard HTML

// --- MQTT Client ---
console.log(`Connecting to MQTT Broker: ${MQTT_BROKER}...`);
const mqttClient = mqtt.connect(MQTT_BROKER);

mqttClient.on('connect', () => {
    console.log(`Connected to MQTT Broker.`);
    
    // Subscribe to movement topic
    mqttClient.subscribe(MQTT_TOPIC_VS, (err) => {
        if (!err) {
            console.log(`Subscribed to topic: ${MQTT_TOPIC_VS}`);
        } else {
            console.error('MQTT Subscription Error (movement):', err);
        }
    });
    
    // Subscribe to heartbeat topic
    mqttClient.subscribe(MQTT_TOPIC_HB, (err) => {
        if (!err) {
            console.log(`Subscribed to topic: ${MQTT_TOPIC_HB}`);
        } else {
            console.error('MQTT Subscription Error (heartbeat):', err);
        }
    });

    // Face preview for dashboard (separate from movement — keeps ESP payloads small)
    mqttClient.subscribe(MQTT_TOPIC_PREVIEW, (err) => {
        if (!err) {
            console.log(`Subscribed to topic: ${MQTT_TOPIC_PREVIEW}`);
        } else {
            console.error('MQTT Subscription Error (preview):', err);
        }
    });
});

mqttClient.on('message', (topic, message) => {
    const msgString = message.toString();

    try {
        const data = JSON.parse(msgString);
        if (topic === MQTT_TOPIC_PREVIEW) {
            console.log(`MQTT IN [${topic}]: preview locked=${data.locked} target=${data.target}`);
        } else {
            console.log(`MQTT IN [${topic}]: ${msgString}`);
        }
        broadcast(JSON.stringify(data));
    } catch (e) {
        console.error('Failed to parse MQTT message:', e.message);
        broadcast(msgString);
    }
});

// --- WebSocket Server ---
const wss = new WebSocket.Server({ port: WS_PORT });

console.log(`WebSocket Server started on port ${WS_PORT}`);

wss.on('connection', (ws) => {
    console.log('New WebSocket Client connected');

    // Send initial status
    ws.send(JSON.stringify({ type: 'STATUS', message: 'Connected to Vision Backend' }));

    ws.on('close', () => {
        console.log('Client disconnected');
    });
});

function broadcast(data) {
    wss.clients.forEach((client) => {
        if (client.readyState === WebSocket.OPEN) {
            client.send(data);
        }
    });
}

// --- HTTP Server for Dashboard ---
const server = http.createServer((req, res) => {
    if (req.url === '/' || req.url === '/index.html') {
        fs.readFile(path.join(__dirname, '../../dashboard/index.html'), (err, data) => {
            if (err) {
                res.writeHead(500);
                res.end('Error loading dashboard');
                return;
            }
            res.writeHead(200, { 'Content-Type': 'text/html' });
            res.end(data);
        });
    } else {
        res.writeHead(404);
        res.end('Not Found');
    }
});

server.listen(HTTP_PORT, () => {
    console.log(`HTTP Dashboard running on http://localhost:${HTTP_PORT}`);
});
