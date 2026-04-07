class FutuDataProvider:
    def __init__(self, config):
        self.host = config.get("host", "127.0.0.1")
        self.port = config.get("port", 11111)

    def get_ah_pairs(self):
        return {"SH.601318": "HK.02318", "SH.601398": "HK.01398"}
