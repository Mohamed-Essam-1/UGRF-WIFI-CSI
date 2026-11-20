// ===== ESP32 RX - DEBUG sketch =====
// Prints, once per second: CSI packets per second, last CSI length, average RSSI.
// Use it to test the link at different distances. Serial Monitor: 115200 baud.
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>

#define WIFI_CHANNEL 6   // must match the TX

volatile uint32_t cbCount = 0;
volatile int lastLen = 0;
volatile int32_t rssiSum = 0;

void csiCallback(void *ctx, wifi_csi_info_t *info) {
  if (!info) return;
  cbCount = cbCount + 1;
  lastLen = info->len;
  rssiSum = rssiSum + info->rx_ctrl.rssi;
}

// Arduino-ESP32 core 3.x signature
void onRecv(const esp_now_recv_info_t *info, const uint8_t *data, int len) {}

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);

  esp_now_init();
  esp_now_register_recv_cb(onRecv);

  wifi_csi_config_t cfg = {};
  cfg.lltf_en = true;
  cfg.ltf_merge_en = true;
  esp_wifi_set_csi_config(&cfg);
  esp_wifi_set_csi_rx_cb(csiCallback, NULL);
  esp_wifi_set_csi(true);

  Serial.println("RX debug ready");
}

void loop() {
  delay(1000);
  uint32_t n = cbCount;
  int32_t s = rssiSum;
  cbCount = 0;
  rssiSum = 0;
  Serial.printf("packets/s=%lu  lastLen=%d  avgRSSI=%d\n",
                (unsigned long)n, lastLen, n ? (int)(s / (int32_t)n) : 0);
}
