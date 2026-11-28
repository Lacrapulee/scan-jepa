mod engine;
mod util;

use engine::Engine;

pub fn start() -> usize {
    let mut e = Engine::new(); // Type::f via `use` -> engine.rs Engine.new
    e.run(); // méthode sur une variable : non résolu
    util::checksum(PAYLOAD) // chemin relatif au module -> util.rs checksum
}

// Intégré au binaire à la compilation (scénario façon xz) : references [embeds]
static PAYLOAD: &[u8] = include_bytes!("../../../tests/files/bad.xz");
