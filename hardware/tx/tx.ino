// ===== ESP32 #1 : TRANSMITTER =====
// Sends small ESP-NOW broadcast packets at a fixed rate.
// The receiver extracts CSI from every packet it hears.
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>

#define WIFI_CHANNEL 6     // MUST be the same on TX and RX
#define SEND_PERIOD_MS 20  // 20 ms = 50 packets/second

uint8_t broadcastAddr[] = { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
uint32_t seq = 0;

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();

  // force the radio onto a fixed channel
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);

  if (esp_now_init() != ESP_OK) {
    esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_6M);
    Serial.println("ESP-NOW init failed");
    while (true) delay(1000);
  }

  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, broadcastAddr, 6);
  peer.channel = WIFI_CHANNEL;
  peer.encrypt = false;
  esp_now_add_peer(&peer);
  esp_err_t r = esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_6M);
  Serial.printf("rate cfg: %s\n", esp_err_to_name(r));
  Serial.println("TX ready");
}

void loop() {
  esp_err_t e = esp_now_send(broadcastAddr, (uint8_t *)&seq, sizeof(seq));
  if (seq % 50 == 0) Serial.printf("sent %lu, err=%s\n", (unsigned long)seq, esp_err_to_name(e));
  seq++;
  delay(SEND_PERIOD_MS);
}
