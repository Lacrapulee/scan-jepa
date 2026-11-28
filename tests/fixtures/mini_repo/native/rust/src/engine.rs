use crate::util::log;

pub struct Engine {
    n: usize,
}

impl Engine {
    pub fn new() -> Self {
        log("new"); // nom importé par `use` -> util.rs log
        Engine { n: 0 }
    }

    pub fn run(&mut self) {
        self.reset(); // self -> Engine.reset
        assert_eq!(helper(self.n), 0); // appel DANS une macro -> helper
    }

    fn reset(&mut self) {
        self.n = 0;
    }
}

impl std::fmt::Display for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Engine")
    }
}

impl std::fmt::Debug for Engine {
    // même nom `fmt` : fusionné avec le précédent (n_overloads = 2)
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Engine({})", self.n)
    }
}

fn helper(x: usize) -> usize {
    x * 0
}
