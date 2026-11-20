// ===== ESP32 #2 : RECEIVER (CSI extractor) =====
// For every received packet, the WiFi driver calls csiCallback()
// with the CSI. We queue it and print it over Serial as one CSV line:
//   CSI,<millis>,<rssi>,<len>,<128 signed bytes (imag,real pairs)>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>

#define WIFI_CHANNEL 6
#define CSI_LEN 128           // 64 subcarriers x (imag, real)

typedef struct {
  uint32_t t;
  int8_t rssi;
  int8_t data[CSI_LEN];
} CsiPacket;

QueueHandle_t csiQueue;

// Runs inside the WiFi task -> keep it SHORT (no Serial here!)
void csiCallback(void *ctx, wifi_csi_info_t *info) {
  if (!info || !info->buf || info->len != CSI_LEN) return;
  CsiPacket p;
  p.t = millis();
  p.rssi = info->rx_ctrl.rssi;
  memcpy(p.data, info->buf, CSI_LEN);
  xQueueSend(csiQueue, &p, 0);   // drop packet if queue is full
}

// ESP-NOW needs a receive callback registered (we don't use the payload)
// Arduino-ESP32 core 3.x signature. For core 2.x use:
//   void onRecv(const uint8_t *mac, const uint8_t *data, int len) {}
void onRecv(const esp_now_recv_info_t *info, const uint8_t *data, int len) {}

void setup() {
  Serial.begin(921600);
  csiQueue = xQueueCreate(64, sizeof(CsiPacket));

  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);

  if (esp_now_init() != ESP_OK) {
    Serial.println("ESP-NOW init failed");
    while (true) delay(1000);
  }
  esp_now_register_recv_cb(onRecv);

  // CSI configuration: use only the legacy LTF (64 subcarriers)
  wifi_csi_config_t cfg = {};
  cfg.lltf_en = true;
  cfg.htltf_en = false;
  cfg.stbc_htltf2_en = false;
  cfg.ltf_merge_en = true;
  cfg.channel_filter_en = false;
  cfg.manu_scale = false;
  cfg.shift = 0;
  esp_wifi_set_csi_config(&cfg);
  esp_wifi_set_csi_rx_cb(csiCallback, NULL);
  esp_wifi_set_csi(true);

  Serial.println("RX ready");
}

void loop() {
  CsiPacket p;
  static char line[1024];
  if (xQueueReceive(csiQueue, &p, portMAX_DELAY) == pdTRUE) {
    int n = snprintf(line, sizeof(line), "CSI,%lu,%d,%d", (unsigned long)p.t, p.rssi, CSI_LEN);
    for (int i = 0; i < CSI_LEN; i++) {
      n += snprintf(line + n, sizeof(line) - n, ",%d", p.data[i]);
    }
    Serial.println(line);
  }
}
